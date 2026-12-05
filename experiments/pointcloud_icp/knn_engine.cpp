// knn_engine.cpp - point-cloud registration (ICP) on real 3D scans, with the
// nearest-neighbour search written as a GEMM + argmin at levels L0-L6.
//
// Scenario. A 3D scanner (or a robot / AR headset) captures a new scan that has
// to be aligned to a reference model before the next scan arrives. Iterative
// Closest Point (Besl & McKay 1992) repeats: (1) for every source point find the
// nearest target point, (2) solve the best rigid motion for those pairs
// (closed form, Horn 1987), (3) move the source. Step (1) is an N x M distance
// "GEMM" with K = 3 plus a row argmin and costs > 99% of the time; ICP runs it
// 20-50 times per scan. GPU brute-force kNN built on GEMM is the approach of
// Garcia, Debreuve & Barlaud (2008, 2010).
//
// Modes
//   (default)  benchmark every level on one kNN problem; verify against a
//              float64 brute force on sampled queries        -> knn_benchmark.csv
//   --scale    N = M sweep on the large dragon scan           -> knn_scaling.csv
//   --icp      full ICP runs with a list of levels, errors against the known
//              pose, per-iteration trace and frames for 3D plots -> icp_*.csv/json
//
// Scenes
//   bunny, armadillo, dragon, dragon_full: the scan is its own target; the source
//     is a different random subset of it, cropped to ~80 % overlap, with sensor
//     noise, moved by a known rigid motion. ICP must recover that motion.
//   redwood: two real RGB-D fragments of a living room (redwood_1 -> redwood_0),
//     starting 5 degrees / 5 cm away from the reference pose in pairs.txt.
//
// Clouds are centred on the target and scaled to unit extent before the search,
// so the float32 expansion |t|^2 - 2 q.t keeps its precision; errors are
// reported back in the original units.

#include "knn_kernels.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#if defined(_WIN32)
#include <direct.h>
#endif

using namespace knn;

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

template <class F>
double time_ms(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

std::string fmt(double v, int p) {
    if (std::isnan(v)) return "";
    std::ostringstream os;
    os << std::fixed << std::setprecision(p) << v;
    return os.str();
}

std::string join_path(const std::string& a, const std::string& b) { return a.empty() ? b : a + "/" + b; }

void make_directory(const std::string& p) {
#if defined(_WIN32)
    _mkdir(p.c_str());
#else
    mkdir(p.c_str(), 0755);
#endif
}

std::string csv_quote(const std::string& s) {
    if (s.find_first_of(",\"\n") == std::string::npos) return s;
    std::string o = "\"";
    for (char c : s) o += (c == '"') ? std::string("\"\"") : std::string(1, c);
    return o + "\"";
}

using Mat3 = std::array<std::array<double, 3>, 3>;
using Vec3 = std::array<double, 3>;

struct Rigid {  // p -> R p + t
    Mat3 R{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    Vec3 t{0, 0, 0};
    Vec3 apply(const Vec3& p) const {
        return {R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2] + t[0],
                R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2] + t[1],
                R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2] + t[2]};
    }
    Rigid then(const Rigid& b) const {  // b after this: p -> b(this(p))
        Rigid c;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) c.R[i][j] = b.R[i][0] * R[0][j] + b.R[i][1] * R[1][j] + b.R[i][2] * R[2][j];
            c.t[i] = b.R[i][0] * t[0] + b.R[i][1] * t[1] + b.R[i][2] * t[2] + b.t[i];
        }
        return c;
    }
    Rigid inverse() const {
        Rigid c;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) c.R[i][j] = R[j][i];
        for (int i = 0; i < 3; ++i) c.t[i] = -(c.R[i][0] * t[0] + c.R[i][1] * t[1] + c.R[i][2] * t[2]);
        return c;
    }
};

Rigid axis_angle(Vec3 axis, double deg, Vec3 t) {
    const double n = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    for (auto& a : axis) a /= n;
    const double th = deg * M_PI / 180.0, c = std::cos(th), s = std::sin(th), C = 1 - c;
    const double x = axis[0], y = axis[1], z = axis[2];
    Rigid r;
    r.R = {{{c + x * x * C, x * y * C - z * s, x * z * C + y * s},
            {y * x * C + z * s, c + y * y * C, y * z * C - x * s},
            {z * x * C - y * s, z * y * C + x * s, c + z * z * C}}};
    r.t = t;
    return r;
}

double rotation_angle_deg(const Mat3& A, const Mat3& B) {  // angle of A^T B
    double tr = 0;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) tr += A[k][i] * B[k][i];
    return std::acos(std::clamp((tr - 1) / 2, -1.0, 1.0)) * 180.0 / M_PI;
}

// Largest eigenvector of a symmetric 4x4 matrix (cyclic Jacobi).
std::array<double, 4> top_eigenvector(std::array<std::array<double, 4>, 4> a) {
    std::array<std::array<double, 4>, 4> v{};
    for (int i = 0; i < 4; ++i) v[i][i] = 1;
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0;
        for (int p = 0; p < 4; ++p)
            for (int q = p + 1; q < 4; ++q) off += a[p][q] * a[p][q];
        if (off < 1e-30) break;
        for (int p = 0; p < 4; ++p)
            for (int q = p + 1; q < 4; ++q) {
                if (std::fabs(a[p][q]) < 1e-300) continue;
                const double th = 0.5 * std::atan2(2 * a[p][q], a[q][q] - a[p][p]);
                const double c = std::cos(th), s = std::sin(th);
                for (int k = 0; k < 4; ++k) {
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (int k = 0; k < 4; ++k) {
                    const double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (int k = 0; k < 4; ++k) {
                    const double vkp = v[k][p], vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (a[i][i] > a[best][best]) best = i;
    return {v[0][best], v[1][best], v[2][best], v[3][best]};
}

// Best rigid motion src -> dst for paired points (Horn's quaternion method).
Rigid horn(const std::vector<Vec3>& src, const std::vector<Vec3>& dst) {
    const double n = static_cast<double>(src.size());
    Vec3 cs{0, 0, 0}, cd{0, 0, 0};
    for (std::size_t i = 0; i < src.size(); ++i)
        for (int k = 0; k < 3; ++k) { cs[k] += src[i][k]; cd[k] += dst[i][k]; }
    for (int k = 0; k < 3; ++k) { cs[k] /= n; cd[k] /= n; }
    double S[3][3] = {};
    for (std::size_t i = 0; i < src.size(); ++i)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) S[a][b] += (src[i][a] - cs[a]) * (dst[i][b] - cd[b]);
    const double Sxx = S[0][0], Sxy = S[0][1], Sxz = S[0][2], Syx = S[1][0], Syy = S[1][1], Syz = S[1][2],
                 Szx = S[2][0], Szy = S[2][1], Szz = S[2][2];
    std::array<std::array<double, 4>, 4> N = {{{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                                               {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                                               {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                                               {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}}};
    const auto q = top_eigenvector(N);
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    Rigid r;
    r.R = {{{w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)},
            {2 * (y * x + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)},
            {2 * (z * x - w * y), 2 * (z * y + w * x), w * w - x * x - y * y + z * z}}};
    const Vec3 rc = r.apply(cs);
    for (int k = 0; k < 3; ++k) r.t[k] = cd[k] - rc[k];
    return r;
}

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

std::vector<float> load_cloud(const std::string& dir, const std::string& name) {
    const std::string path = join_path(dir, name + ".f32");
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path + " - run prepare_data.py first" +
                                      (name == "dragon_full" ? " (with --big)" : ""));
    const auto bytes = static_cast<std::size_t>(in.tellg());
    std::vector<float> v(bytes / sizeof(float));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

bool file_exists(const std::string& p) {
    std::ifstream f(p);
    return static_cast<bool>(f);
}

std::map<std::string, Rigid> load_pairs(const std::string& dir) {
    std::map<std::string, Rigid> out;
    std::ifstream in(join_path(dir, "pairs.txt"));
    std::string s, t;
    while (in >> s >> t) {
        double m[16];
        for (double& v : m) in >> v;
        Rigid r;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) r.R[i][j] = m[4 * i + j];
            r.t[i] = m[4 * i + 3];
        }
        out[s + "->" + t] = r;
    }
    return out;
}

std::vector<std::size_t> random_subset(std::size_t n, std::size_t k, std::mt19937_64& rng) {
    std::vector<std::size_t> idx(n);
    for (std::size_t i = 0; i < n; ++i) idx[i] = i;
    if (k >= n) return idx;
    for (std::size_t i = 0; i < k; ++i) std::swap(idx[i], idx[i + rng() % (n - i)]);
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

struct Scene {
    std::string name, description, units;
    std::vector<Vec3> src, tgt;  // original units; src in its own (scanner) frame
    Rigid truth;                 // maps src into the target frame
    Rigid init;                  // starting guess for ICP
    double extent = 1;           // target bounding-box max side, original units
};

// Build a scene. N, M = 0 means "use the natural sizes".
Scene make_scene(const std::string& dir, const std::string& name, std::size_t N, std::size_t M, unsigned seed) {
    Scene sc;
    sc.name = name;
    std::mt19937_64 rng(seed);
    auto to_vec = [](const std::vector<float>& f, const std::vector<std::size_t>& pick) {
        std::vector<Vec3> v;
        v.reserve(pick.size());
        for (std::size_t i : pick) v.push_back({f[3 * i], f[3 * i + 1], f[3 * i + 2]});
        return v;
    };
    if (name == "redwood") {
        const auto a = load_cloud(dir, "redwood_1"), b = load_cloud(dir, "redwood_0");
        const auto pairs = load_pairs(dir);
        const auto it = pairs.find("redwood_1->redwood_0");
        if (it == pairs.end()) throw std::runtime_error("redwood_1->redwood_0 missing in pairs.txt");
        const std::size_t na = a.size() / 3, nb = b.size() / 3;
        sc.src = to_vec(a, random_subset(na, N ? N : na, rng));
        sc.tgt = to_vec(b, random_subset(nb, M ? M : nb, rng));
        sc.truth = it->second;
        sc.units = "m";
        sc.description = "real RGB-D fragments redwood_1 -> redwood_0 (living room), reference pose from init.log";
        // Start 5 degrees and 5 cm away from the reference pose.
        sc.init = sc.truth.then(axis_angle({0.3, 1.0, 0.2}, 5.0, {0.05, -0.03, 0.02}));
    } else {
        const auto f = load_cloud(dir, name);
        const std::size_t n = f.size() / 3;
        sc.tgt = to_vec(f, random_subset(n, M ? M : n, rng));
        // Source: an independent random subset (different sample positions), cropped
        // to ~80 % by a plane, plus Gaussian noise of 0.2 % of the extent.
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], double(f[3 * i + k])); hi[k] = std::max(hi[k], double(f[3 * i + k])); }
        const double ext = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        const double cut = lo[0] + 0.8 * (hi[0] - lo[0]);
        std::vector<std::size_t> keep;
        for (std::size_t i = 0; i < n; ++i)
            if (f[3 * i] <= cut) keep.push_back(i);
        std::vector<std::size_t> pick;
        const std::size_t want = N ? N : static_cast<std::size_t>(0.8 * (M ? M : n));
        for (std::size_t k : random_subset(keep.size(), want, rng)) pick.push_back(keep[k]);
        auto src = to_vec(f, pick);
        std::normal_distribution<double> g(0.0, 0.002 * ext);
        // Known motion of the scanner: 12 degrees about a tilted axis + 4 % of the extent.
        const Rigid motion = axis_angle({0.2, 1.0, 0.35}, 12.0, {0.04 * ext, -0.025 * ext, 0.03 * ext});
        const Rigid to_scan = motion.inverse();
        for (auto& p : src) {
            Vec3 q = to_scan.apply(p);
            for (auto& c : q) c += g(rng);
            p = q;
        }
        sc.src = std::move(src);
        sc.truth = motion;
        sc.init = Rigid{};
        sc.units = "model units";
        sc.description = name + " scan vs a noisy, cropped (~80 %) resampled copy moved by 12 deg / 4 % of extent";
    }
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto& p : sc.tgt)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
    sc.extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    return sc;
}

// Normalisation: x' = (x - c) * s with c the target centroid, s = 1 / extent.
struct Frame {
    Vec3 c{0, 0, 0};
    double s = 1;
    Vec3 to(const Vec3& p) const { return {(p[0] - c[0]) * s, (p[1] - c[1]) * s, (p[2] - c[2]) * s}; }
};

Frame frame_for(const Scene& sc) {
    Frame f;
    for (const auto& p : sc.tgt)
        for (int k = 0; k < 3; ++k) f.c[k] += p[k];
    for (int k = 0; k < 3; ++k) f.c[k] /= static_cast<double>(sc.tgt.size());
    f.s = 1.0 / sc.extent;
    return f;
}

void fill(PointSet& P, const std::vector<Vec3>& pts) {
    P.resize(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        P.x[i] = static_cast<float>(pts[i][0]);
        P.y[i] = static_cast<float>(pts[i][1]);
        P.z[i] = static_cast<float>(pts[i][2]);
    }
    P.update_norms();
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options {
    std::string data_dir = "data", out_dir = "results", scene = "dragon";
    std::size_t n = 0, m = 0;          // 0 = natural sizes
    int repeats = 3;
    int only = -1;
    bool verify = true, scale = false, icp = false;
    std::vector<int> icp_levels;       // empty = 3 + every GPU level
    std::size_t sample = 2048;         // queries checked against float64
    double l0_max_pairs = 2e10;        // skip L0 beyond this many pairs
    double scale_limit_ms = 15000;     // stop a level in --scale once a size would exceed this
    int max_iter = 200;                // upper bound; a run stops earlier once the RMSE stops changing
    double max_corr = -1;
    double eval_thr = 0;            // evaluation threshold, fraction of extent; 0 = scene default              // correspondence cut-off, fraction of the target extent (-1 = scene default)
    unsigned seed = 7;
};

// ---------------------------------------------------------------------------
// One timed kNN call
// ---------------------------------------------------------------------------

struct Run {
    double ms = 0;
    GpuTiming gpu;
};

Run timed_call(const LevelInfo& L, const PointSet& Q, const PointSet& T, std::vector<int>& idx,
               std::vector<float>& d2, int repeats, int warmup) {
    for (int w = 0; w < warmup; ++w) L.fn(Q, T, idx.data(), d2.data());
    std::vector<double> t, h, k, d;
    GpuTiming last;
    for (int r = 0; r < repeats; ++r) {
        t.push_back(time_ms([&] { L.fn(Q, T, idx.data(), d2.data()); }));
#ifdef KNN_WITH_CUDA
        if (L.gpu) {
            last = gpu_last_timing();
            h.push_back(last.h2d_ms);
            k.push_back(last.kernel_ms);
            d.push_back(last.d2h_ms);
        }
#endif
    }
    Run out;
    out.ms = median(t);
    if (L.gpu) {
        out.gpu = last;
        out.gpu.h2d_ms = median(h);
        out.gpu.kernel_ms = median(k);
        out.gpu.d2h_ms = median(d);
    }
    return out;
}

// float64 brute force on a sample of queries; a result counts as correct if its
// distance (recomputed in float64) is within 1e-6 of the true minimum (ties).
struct Check {
    double exact = 0, correct = 0, max_rel = 0;
};

Check check_sample(const PointSet& Q, const PointSet& T, const std::vector<int>& idx, std::size_t sample) {
    Check c;
    const std::size_t N = Q.size(), M = T.size(), step = std::max<std::size_t>(1, N / std::max<std::size_t>(sample, 1));
    std::size_t cnt = 0;
    for (std::size_t i = 0; i < N; i += step) {
        double best = 1e300;
        std::size_t bj = 0;
        for (std::size_t j = 0; j < M; ++j) {
            const double dx = double(Q.x[i]) - T.x[j], dy = double(Q.y[i]) - T.y[j], dz = double(Q.z[i]) - T.z[j];
            const double d = dx * dx + dy * dy + dz * dz;
            if (d < best) { best = d; bj = j; }
        }
        const std::size_t j = static_cast<std::size_t>(idx[i]);
        const double dx = double(Q.x[i]) - T.x[j], dy = double(Q.y[i]) - T.y[j], dz = double(Q.z[i]) - T.z[j];
        const double got = dx * dx + dy * dy + dz * dz;
        if (j == bj) c.exact += 1;
        if (got <= best + 1e-6) c.correct += 1;
        c.max_rel = std::max(c.max_rel, (got - best) / std::max(best, 1e-12));
        ++cnt;
    }
    c.exact /= static_cast<double>(cnt);
    c.correct /= static_cast<double>(cnt);
    return c;
}

std::string device_label(const LevelInfo& L) {
#ifdef KNN_WITH_CUDA
    if (L.gpu) return gpu_device_name();
#endif
    return L.multithreaded ? "cpu x" + std::to_string(max_threads()) : "cpu x1";
}

const char* kGpuCols = "h2d_ms,kernel_ms,d2h_ms,h2d_bytes,d2h_bytes,dram_model_bytes";

std::string gpu_cols(const LevelInfo& L, const Run& r) {
    if (!L.gpu) return ",,,,,";
    return fmt(r.gpu.h2d_ms, 3) + "," + fmt(r.gpu.kernel_ms, 3) + "," + fmt(r.gpu.d2h_ms, 3) + "," +
           fmt(r.gpu.h2d_bytes, 0) + "," + fmt(r.gpu.d2h_bytes, 0) + "," + fmt(r.gpu.dram_model_bytes, 0);
}

// ---------------------------------------------------------------------------
// Mode 1: benchmark every level on one problem
// ---------------------------------------------------------------------------

int run_benchmark(const Options& opt) {
    const Scene sc = make_scene(opt.data_dir, opt.scene, opt.n, opt.m, opt.seed);
    const Frame fr = frame_for(sc);
    std::vector<Vec3> s0, t0;
    for (const auto& p : sc.src) s0.push_back(fr.to(sc.init.apply(p)));
    for (const auto& p : sc.tgt) t0.push_back(fr.to(p));
    PointSet Q, T;
    fill(Q, s0);
    fill(T, t0);
    const double pairs = double(Q.size()) * double(T.size());
    std::cout << "Scene '" << sc.name << "': " << sc.description << "\n"
              << "kNN problem: " << Q.size() << " queries x " << T.size() << " targets = " << fmt(pairs / 1e9, 2)
              << " G pairs, " << fmt(pairs * kFlopPerPair / 1e9, 1) << " GFLOP per search (8 FLOP/pair)\n";
#ifdef KNN_WITH_CUDA
    std::cout << "GPU: " << gpu_device_name() << "\n";
#endif
    std::cout << "\n";
    std::ofstream csv(join_path(opt.out_dir, "knn_benchmark.csv"));
    csv << "scene,level,kernel,threads,device,queries,targets,gpairs,gflop,ms,gpairs_per_s,gflops,speedup,"
           "verified,exact_match,correct,"
        << kGpuCols << "\n";
    std::vector<int> idx(Q.size()), ref_idx;
    std::vector<float> d2(Q.size());
    double l0_ms = std::numeric_limits<double>::quiet_NaN();
    bool all_ok = true;
    std::cout << std::left << std::setw(24) << "level" << std::right << std::setw(12) << "ms" << std::setw(12)
              << "Gpairs/s" << std::setw(10) << "GFLOPS" << std::setw(10) << "speedup" << std::setw(12) << "correct"
              << "\n" << std::string(80, '-') << "\n";
    for (const auto& L : levels()) {
        if (opt.only >= 0 && L.level != opt.only) continue;
        if (L.level == 0 && pairs > opt.l0_max_pairs) {
            std::cout << std::left << std::setw(24) << L.name << "skipped (" << fmt(pairs / 1e9, 1)
                      << " G pairs > --l0-max-pairs)\n";
            continue;
        }
        const int reps = L.level == 0 ? 1 : opt.repeats;
        const Run r = timed_call(L, Q, T, idx, d2, reps, (L.level == 0) ? 0 : 1);
        if (L.level == 0) l0_ms = r.ms;
        Check c;
        std::string verdict = "skipped";
        if (opt.verify) {
            c = check_sample(Q, T, idx, opt.sample);
            verdict = c.correct >= 0.999 ? "pass" : "FAIL";
            if (verdict == "FAIL") all_ok = false;
        }
        const double gp = pairs / (r.ms * 1e-3) / 1e9;
        std::cout << std::left << std::setw(24) << L.name << std::right << std::setw(12) << fmt(r.ms, 2)
                  << std::setw(12) << fmt(gp, 2) << std::setw(10) << fmt(gp * kFlopPerPair, 1) << std::setw(10)
                  << (std::isnan(l0_ms) ? std::string("n/a") : fmt(l0_ms / r.ms, 1) + "x") << std::setw(12)
                  << (opt.verify ? fmt(100 * c.correct, 2) + "%" : std::string("-"));
        if (L.gpu)
            std::cout << "   (H2D " << fmt(r.gpu.h2d_ms, 2) << " + kernel " << fmt(r.gpu.kernel_ms, 2) << " + D2H "
                      << fmt(r.gpu.d2h_ms, 2) << " ms)";
        std::cout << "\n";
        csv << sc.name << ',' << L.level << ',' << L.name << ',' << (L.multithreaded ? max_threads() : 1) << ','
            << csv_quote(device_label(L)) << ',' << Q.size() << ',' << T.size() << ',' << fmt(pairs / 1e9, 4) << ','
            << fmt(pairs * kFlopPerPair / 1e9, 3) << ',' << fmt(r.ms, 3) << ',' << fmt(gp, 3) << ','
            << fmt(gp * kFlopPerPair, 2) << ',' << fmt(l0_ms / r.ms, 2) << ',' << verdict << ','
            << fmt(c.exact, 5) << ',' << fmt(c.correct, 5) << ',' << gpu_cols(L, r) << '\n';
    }
    std::cout << "\nCSV written: " << join_path(opt.out_dir, "knn_benchmark.csv") << "\n";
    return all_ok ? 0 : 2;
}

// ---------------------------------------------------------------------------
// Mode 2: size sweep (N = M) on the largest scan available
// ---------------------------------------------------------------------------

int run_scale(const Options& opt) {
    const std::string cloud = file_exists(join_path(opt.data_dir, "dragon_full.f32")) ? "dragon_full" : "dragon";
    const auto f = load_cloud(opt.data_dir, cloud);
    const std::size_t n_all = f.size() / 3;
    std::vector<std::size_t> sizes;
    for (std::size_t s = 4096; s <= n_all && s <= (std::size_t(1) << 20); s *= 2) sizes.push_back(s);
    std::cout << "Size sweep on '" << cloud << "' (" << n_all << " points), queries = targets = N\n";
    std::ofstream csv(join_path(opt.out_dir, "knn_scaling.csv"));
    csv << "cloud,level,kernel,device,n,gpairs,ms,gpairs_per_s,gflops," << kGpuCols << "\n";
    std::map<int, double> last_ms;  // level -> time at the previous size
    for (std::size_t N : sizes) {
        std::mt19937_64 rng(opt.seed + N);
        std::vector<Vec3> pts;
        for (std::size_t i : random_subset(n_all, N, rng)) pts.push_back({f[3 * i], f[3 * i + 1], f[3 * i + 2]});
        Scene tmp;
        tmp.tgt = pts;
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (const auto& p : pts)
            for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], p[k]); hi[k] = std::max(hi[k], p[k]); }
        tmp.extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
        const Frame fr = frame_for(tmp);
        // Queries: the same points jittered by 0.1 % of the extent (a rescan).
        std::normal_distribution<double> g(0.0, 0.001);
        std::vector<Vec3> tq, qq;
        for (const auto& p : pts) {
            const Vec3 a = fr.to(p);
            tq.push_back(a);
            qq.push_back({a[0] + g(rng), a[1] + g(rng), a[2] + g(rng)});
        }
        PointSet Q, T;
        fill(Q, qq);
        fill(T, tq);
        std::vector<int> idx(N);
        std::vector<float> d2(N);
        const double pairs = double(N) * double(N);
        std::cout << "  N = " << std::setw(8) << N << ":";
        for (const auto& L : levels()) {
            if (opt.only >= 0 && L.level != opt.only) continue;
            if (last_ms.count(L.level) && last_ms[L.level] * 4.0 > opt.scale_limit_ms) continue;  // O(N^2)
            if (L.level == 0 && pairs > opt.l0_max_pairs) continue;
            const Run r = timed_call(L, Q, T, idx, d2, L.level == 0 ? 1 : std::max(1, opt.repeats), L.level == 0 ? 0 : 1);
            last_ms[L.level] = r.ms;
            const double gp = pairs / (r.ms * 1e-3) / 1e9;
            std::cout << "  L" << L.level << " " << fmt(r.ms, 1) << " ms";
            csv << cloud << ',' << L.level << ',' << L.name << ',' << csv_quote(device_label(L)) << ',' << N << ','
                << fmt(pairs / 1e9, 4) << ',' << fmt(r.ms, 3) << ',' << fmt(gp, 3) << ',' << fmt(gp * kFlopPerPair, 2)
                << ',' << gpu_cols(L, r) << '\n';
        }
        std::cout << "\n";
    }
    std::cout << "CSV written: " << join_path(opt.out_dir, "knn_scaling.csv") << "\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Mode 3: ICP
// ---------------------------------------------------------------------------

// Correspondence cut-off as a fraction of the target extent. Scene defaults: 5 %
// for the Stanford scans (12 degree start), 4 cm for the real Redwood fragments,
// whose overlap is partial (the Open3D ICP tutorial uses 2 cm).
double corr_cutoff(const Scene& sc, const Options& opt) {
    if (opt.max_corr > 0) return opt.max_corr;
    return sc.name == "redwood" ? 0.04 / sc.extent : 0.05;
}

// Evaluation threshold as a fraction of the target extent, independent of the correspondence cut-off used
// while iterating: 2 cm for the Redwood fragments (the value in the Open3D ICP tutorial), 1 % elsewhere.
double eval_threshold(const Scene& sc, const Options& opt) {
    if (opt.eval_thr > 0) return opt.eval_thr;
    return sc.name == "redwood" ? 0.02 / sc.extent : 0.01;
}

struct PoseScore {   // reference-free quality of a pose
    double fitness = 0;      // share of source points with a model point within the evaluation threshold
    double inlier_rmse = 0;  // RMS distance of those points, original units
};

struct IcpResult {
    Rigid est;       // original units, src -> target
    int iterations = 0;
    double knn_ms = 0, other_ms = 0, rmse = 0, inlier_frac = 0, rot_err = 0, trans_err = 0;
    PoseScore start, reference, final;
};

IcpResult run_icp(const Scene& sc, const LevelInfo& L, const Options& opt, std::ofstream* trace,
                  std::ofstream* frames) {
    const Frame fr = frame_for(sc);
    std::vector<Vec3> src_n, tgt_n;
    for (const auto& p : sc.src) src_n.push_back(fr.to(p));  // source in its own frame, scaled; centred on target c
    for (const auto& p : sc.tgt) tgt_n.push_back(fr.to(p));
    // A motion X (original units) acts in normalised coordinates as
    // x' -> s (R (x'/s + c) + t - c) = R x' + s (R c + t - c).
    auto to_norm = [&](const Rigid& X) {
        Rigid r = X;
        const Vec3 Rc = X.apply(fr.c);  // R c + t
        for (int k = 0; k < 3; ++k) r.t[k] = fr.s * (Rc[k] - fr.c[k]);
        return r;
    };
    auto to_orig = [&](const Rigid& Xn) {
        Rigid r = Xn;
        Vec3 Rc{0, 0, 0};
        for (int i = 0; i < 3; ++i) Rc[i] = Xn.R[i][0] * fr.c[0] + Xn.R[i][1] * fr.c[1] + Xn.R[i][2] * fr.c[2];
        for (int k = 0; k < 3; ++k) r.t[k] = Xn.t[k] / fr.s + fr.c[k] - Rc[k];
        return r;
    };
    PointSet T, Q;
    fill(T, tgt_n);
    Q.resize(src_n.size());
    std::vector<int> idx(src_n.size());
    std::vector<float> d2(src_n.size());
    Rigid cur = to_norm(sc.init);
    const double mc = corr_cutoff(sc, opt);
    const double cut2 = mc * mc;  // normalised units (extent = 1)
    IcpResult res;
    double prev = 1e300;
    const std::size_t frame_stride = std::max<std::size_t>(1, src_n.size() / 3000);
    auto dump_frame = [&](int it) {
        if (!frames) return;
        *frames << "{\"iteration\":" << it << ",\"points\":[";
        bool first = true;
        for (std::size_t i = 0; i < src_n.size(); i += frame_stride) {
            const Vec3 p = cur.apply(src_n[i]);
            *frames << (first ? "" : ",") << "[" << fmt(p[0], 4) << "," << fmt(p[1], 4) << "," << fmt(p[2], 4) << "]";
            first = false;
        }
        *frames << "]}";
    };
    if (frames) *frames << "[";
    dump_frame(0);
    for (int it = 1; it <= opt.max_iter; ++it) {
        double other = time_ms([&] {
            for (std::size_t i = 0; i < src_n.size(); ++i) {
                const Vec3 p = cur.apply(src_n[i]);
                Q.x[i] = static_cast<float>(p[0]);
                Q.y[i] = static_cast<float>(p[1]);
                Q.z[i] = static_cast<float>(p[2]);
            }
            Q.update_norms();
        });
        const double kms = time_ms([&] { L.fn(Q, T, idx.data(), d2.data()); });
        std::vector<Vec3> a, b;
        double se = 0;
        other += time_ms([&] {
            a.reserve(src_n.size());
            b.reserve(src_n.size());
            for (std::size_t i = 0; i < src_n.size(); ++i) {
                if (d2[i] > cut2) continue;
                a.push_back({Q.x[i], Q.y[i], Q.z[i]});
                const int j = idx[i];
                b.push_back({T.x[j], T.y[j], T.z[j]});
                se += d2[i];
            }
            if (a.size() >= 3) cur = cur.then(horn(a, b));
        });
        res.knn_ms += kms;
        res.other_ms += other;
        const double rmse = a.empty() ? 0 : std::sqrt(se / a.size()) / fr.s;
        const Rigid est = to_orig(cur);
        const double rerr = rotation_angle_deg(est.R, sc.truth.R);
        double terr = 0;
        for (int k = 0; k < 3; ++k) terr += (est.t[k] - sc.truth.t[k]) * (est.t[k] - sc.truth.t[k]);
        terr = std::sqrt(terr);
        res.iterations = it;
        res.rmse = rmse;
        res.inlier_frac = double(a.size()) / double(src_n.size());
        res.rot_err = rerr;
        res.trans_err = terr;
        res.est = est;
        if (trace)
            *trace << sc.name << ',' << L.name << ',' << it << ',' << fmt(rmse, 7) << ',' << fmt(res.inlier_frac, 4)
                   << ',' << fmt(rerr, 5) << ',' << fmt(terr, 7) << ',' << fmt(kms, 3) << ',' << fmt(other, 3) << '\n';
        if (frames && (it <= 5 || it % 5 == 0)) { *frames << ","; dump_frame(it); }
        if (std::fabs(prev - rmse) < 1e-6 * std::max(rmse, 1e-12) + 1e-12) break;
        prev = rmse;
    }
    if (frames) *frames << "]";
    // Score the start pose, the reference pose and the result with the same fixed threshold (not timed).
    const double et = eval_threshold(sc, opt);
    auto score = [&](const Rigid& Xn) {
        for (std::size_t i = 0; i < src_n.size(); ++i) {
            const Vec3 p = Xn.apply(src_n[i]);
            Q.x[i] = static_cast<float>(p[0]);
            Q.y[i] = static_cast<float>(p[1]);
            Q.z[i] = static_cast<float>(p[2]);
        }
        Q.update_norms();
        L.fn(Q, T, idx.data(), d2.data());
        PoseScore ps;
        double se = 0;
        std::size_t n = 0;
        for (std::size_t i = 0; i < src_n.size(); ++i)
            if (d2[i] <= et * et) { se += d2[i]; ++n; }
        ps.fitness = double(n) / double(src_n.size());
        ps.inlier_rmse = n ? std::sqrt(se / double(n)) / fr.s : 0;
        return ps;
    };
    res.start = score(to_norm(sc.init));
    res.reference = score(to_norm(sc.truth));
    res.final = score(cur);
    return res;
}

int run_icp_mode(const Options& opt) {
    const Scene sc = make_scene(opt.data_dir, opt.scene, opt.n, opt.m, opt.seed);
    std::vector<int> want = opt.icp_levels;
    if (want.empty()) {
        want.push_back(3);
        for (const auto& L : levels())
            if (L.gpu) want.push_back(L.level);
    }
    std::cout << "ICP on '" << sc.name << "': " << sc.description << "\n"
              << "source " << sc.src.size() << " points, target " << sc.tgt.size() << " points, cut-off "
              << fmt(corr_cutoff(sc, opt) * sc.extent, 4) << " " << sc.units << "\n\n";
    std::ofstream trace(join_path(opt.out_dir, "icp_trace.csv"));
    trace << "scene,kernel,iteration,rmse,inlier_frac,rot_err_deg,trans_err,knn_ms,other_ms\n";
    std::ofstream summary(join_path(opt.out_dir, "icp_summary.csv"));
    summary << "scene,level,kernel,device,source,target,iterations,knn_ms,other_ms,total_ms,ms_per_iter,rmse,"
               "inlier_frac,rot_err_deg,trans_err,trans_err_pct_extent,units,eval_threshold,fitness_start,inlier_rmse_start,"
               "fitness_reference,inlier_rmse_reference,fitness_final,inlier_rmse_final\n";
    // Final, start and reference poses (source -> target, original units), row-major R then t.
    std::ofstream poses(join_path(opt.out_dir, "icp_poses.csv"));
    poses << "scene,pose,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz\n";
    auto write_pose = [&](const std::string& label, const Rigid& X) {
        poses << sc.name << ',' << label;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) poses << ',' << fmt(X.R[i][j], 9);
        for (int k = 0; k < 3; ++k) poses << ',' << fmt(X.t[k], 9);
        poses << '\n';
    };
    write_pose("start", sc.init);
    write_pose("reference", sc.truth);
    // Frames for the 3D plots (normalised coordinates): target subsample, then the
    // source after selected iterations of the last level in the list.
    std::ofstream fj(join_path(opt.out_dir, "icp_frames.json"));
    {
        const Frame fr = frame_for(sc);
        fj << "{\"scene\":\"" << sc.name << "\",\"target\":[";
        const std::size_t st = std::max<std::size_t>(1, sc.tgt.size() / 6000);
        bool first = true;
        for (std::size_t i = 0; i < sc.tgt.size(); i += st) {
            const Vec3 p = fr.to(sc.tgt[i]);
            fj << (first ? "" : ",") << "[" << fmt(p[0], 4) << "," << fmt(p[1], 4) << "," << fmt(p[2], 4) << "]";
            first = false;
        }
        fj << "],\"frames\":";
    }
    int last_valid = -1;
    for (int lv : want)
        for (const auto& l : levels())
            if (l.level == lv && !(l.level <= 1 && double(sc.src.size()) * sc.tgt.size() * opt.max_iter > 20 * opt.l0_max_pairs))
                last_valid = lv;
    const LevelInfo* fastest = nullptr;
    for (int lv : want) {
        const LevelInfo* L = nullptr;
        for (const auto& l : levels())
            if (l.level == lv) L = &l;
        if (!L) { std::cout << "  level " << lv << " not built in, skipped\n"; continue; }
        if (L->level <= 1 && double(sc.src.size()) * sc.tgt.size() * opt.max_iter > 20 * opt.l0_max_pairs) {
            std::cout << "  " << L->name << " skipped (too slow for full ICP at this size)\n";
            continue;
        }
        // Warm-up (CUDA context, target upload) outside the timed run.
        {
            PointSet a, b;
            fill(a, {{0, 0, 0}});
            fill(b, {{0, 0, 0}, {1, 1, 1}});
            std::vector<int> i1(1);
            std::vector<float> f1(1);
            L->fn(a, b, i1.data(), f1.data());
        }
        const IcpResult r = run_icp(sc, *L, opt, &trace, lv == last_valid ? &fj : nullptr);
        const double total = r.knn_ms + r.other_ms;
        std::cout << "  " << std::left << std::setw(22) << L->name << std::right << std::setw(4) << r.iterations
                  << " iterations, " << std::setw(9) << fmt(total, 1) << " ms (kNN " << fmt(r.knn_ms, 1)
                  << " ms), rot err " << fmt(r.rot_err, 4) << " deg, trans err " << fmt(100 * r.trans_err / sc.extent, 4)
                  << " % of extent, inliers " << fmt(100 * r.inlier_frac, 1) << "%\n";
        summary << sc.name << ',' << L->level << ',' << L->name << ',' << csv_quote(device_label(*L)) << ','
                << sc.src.size() << ',' << sc.tgt.size() << ',' << r.iterations << ',' << fmt(r.knn_ms, 3) << ','
                << fmt(r.other_ms, 3) << ',' << fmt(total, 3) << ',' << fmt(total / r.iterations, 3) << ','
                << fmt(r.rmse, 7) << ',' << fmt(r.inlier_frac, 4) << ',' << fmt(r.rot_err, 5) << ','
                << fmt(r.trans_err, 7) << ',' << fmt(100 * r.trans_err / sc.extent, 4) << ',' << sc.units << ','
                << fmt(eval_threshold(sc, opt) * sc.extent, 6) << ',' << fmt(r.start.fitness, 4) << ',' << fmt(r.start.inlier_rmse, 7) << ','
                << fmt(r.reference.fitness, 4) << ',' << fmt(r.reference.inlier_rmse, 7) << ',' << fmt(r.final.fitness, 4) << ','
                << fmt(r.final.inlier_rmse, 7) << '\n';
        write_pose(L->name, r.est);
        std::cout << "      fitness within " << fmt(eval_threshold(sc, opt) * sc.extent, 4) << ' ' << sc.units << ": start "
                  << fmt(100 * r.start.fitness, 1) << "%, reference pose " << fmt(100 * r.reference.fitness, 1) << "%, result "
                  << fmt(100 * r.final.fitness, 1) << "% (inlier RMSE " << fmt(r.reference.inlier_rmse, 5) << " -> "
                  << fmt(r.final.inlier_rmse, 5) << ")\n";
        fastest = L;
    }
    if (fastest) fj << ",\"kernel\":\"" << fastest->name << "\"";
    else fj << "[]";
    fj << "}";
    std::cout << "\nWritten: icp_summary.csv, icp_poses.csv, icp_trace.csv, icp_frames.json"
              << (fastest ? " (frames from " + std::string(fastest->name) + ")" : "") << "\n";
    return 0;
}

// ---------------------------------------------------------------------------

void usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --data DIR          prepared clouds (default data; run prepare_data.py first)\n"
              << "  --out DIR           output directory (default results)\n"
              << "  --scene NAME        bunny | armadillo | dragon (default) | dragon_full | redwood\n"
              << "  --n N, --m M        source / target points (default: natural sizes)\n"
              << "  --repeats R         timed repetitions per level (median; default 3)\n"
              << "  --only L            run one level only\n"
              << "  --no-verify         skip the float64 check on sampled queries\n"
              << "  --sample S          queries checked against float64 (default 2048)\n"
              << "  --l0-max-pairs P    skip L0 above P pairs (default 2e10)\n"
              << "  --scale             N = M size sweep on the dragon scan\n"
              << "  --scale-limit-ms T  stop a level once its next size would exceed T ms (default 15000)\n"
              << "  --icp               ICP runs; --icp-levels 3,5,6 (default L3 + GPU levels)\n"
              << "  --max-iter I        ICP iteration limit (default 200)  --max-corr F  cut-off, fraction of extent (0.05)\n"
              << "  --eval-thr F        threshold for the fitness score, fraction of extent (default 2 cm on redwood, else 0.01)\n"
              << "  --seed S            sampling / noise seed (default 7)\n"
              << "Levels 4-6 are present when built with `make cuda`"
              << (kHaveCuda ? " (this binary: yes).\n" : " (this binary: no).\n");
}

Options parse(int argc, char** argv) {
    Options o;
    auto need = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + argv[i]);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--data") o.data_dir = need(i);
        else if (a == "--out") o.out_dir = need(i);
        else if (a == "--scene") o.scene = need(i);
        else if (a == "--n") o.n = std::stoull(need(i));
        else if (a == "--m") o.m = std::stoull(need(i));
        else if (a == "--repeats") o.repeats = std::max(1, std::stoi(need(i)));
        else if (a == "--only") o.only = std::stoi(need(i));
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--sample") o.sample = std::stoull(need(i));
        else if (a == "--l0-max-pairs") o.l0_max_pairs = std::stod(need(i));
        else if (a == "--scale") o.scale = true;
        else if (a == "--scale-limit-ms") o.scale_limit_ms = std::stod(need(i));
        else if (a == "--icp") o.icp = true;
        else if (a == "--icp-levels") {
            std::stringstream ss(need(i));
            std::string part;
            while (std::getline(ss, part, ',')) o.icp_levels.push_back(std::stoi(part));
        }
        else if (a == "--max-iter") o.max_iter = std::stoi(need(i));
        else if (a == "--max-corr") o.max_corr = std::stod(need(i));
        else if (a == "--eval-thr") o.eval_thr = std::stod(need(i));
        else if (a == "--seed") o.seed = static_cast<unsigned>(std::stoul(need(i)));
        else throw std::invalid_argument("unknown option: " + a);
    }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse(argc, argv);
        make_directory(opt.out_dir);
        if (opt.scale) return run_scale(opt);
        if (opt.icp) return run_icp_mode(opt);
        return run_benchmark(opt);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
