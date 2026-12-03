// test_knn_cuda.cpp - correctness of the GPU kNN levels (make test-cuda).
//
// Random clouds of awkward sizes (1 point, one below / at / above a tile, queries
// far from the targets, duplicate targets to force ties) are checked against a
// float64 brute force: the returned target must be a true nearest neighbour
// (its float64 distance within 1e-6 of the minimum) and the returned distance
// must match. It also checks that a changed target (new PointSet::version) is
// re-uploaded, and that the L4 chunking works when D does not fit in one chunk.

#include "knn_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <random>

namespace {

void random_cloud(knn::PointSet& P, std::size_t n, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> u(-scale, scale);
    P.resize(n);
    for (std::size_t i = 0; i < n; ++i) { P.x[i] = u(rng); P.y[i] = u(rng); P.z[i] = u(rng); }
    P.update_norms();
}

bool check(const char* level, knn::KnnFn fn, const knn::PointSet& Q, const knn::PointSet& T, const char* what) {
    std::vector<int> idx(Q.size(), -1);
    std::vector<float> d2(Q.size(), -1.f);
    fn(Q, T, idx.data(), d2.data());
    std::size_t bad = 0;
    double worst = 0;
    for (std::size_t i = 0; i < Q.size(); ++i) {
        double best = 1e300;
        for (std::size_t j = 0; j < T.size(); ++j) {
            const double dx = double(Q.x[i]) - T.x[j], dy = double(Q.y[i]) - T.y[j], dz = double(Q.z[i]) - T.z[j];
            best = std::min(best, dx * dx + dy * dy + dz * dz);
        }
        const int j = idx[i];
        if (j < 0 || static_cast<std::size_t>(j) >= T.size()) { ++bad; continue; }
        const double dx = double(Q.x[i]) - T.x[j], dy = double(Q.y[i]) - T.y[j], dz = double(Q.z[i]) - T.z[j];
        const double got = dx * dx + dy * dy + dz * dz;
        if (got > best + 1e-6 || std::fabs(double(d2[i]) - best) > 2e-5 + 1e-4 * best) ++bad;
        worst = std::max(worst, got - best);
    }
    const auto& t = knn::gpu_last_timing();
    std::printf("%-4s %-22s %6zu x %6zu  %-30s worst %.1e  H2D %.3f kernel %.3f D2H %.3f ms\n", bad ? "FAIL" : "ok",
                level, Q.size(), T.size(), what, worst, t.h2d_ms, t.kernel_ms, t.d2h_ms);
    return bad == 0;
}

}  // namespace

int main() {
    try {
        std::printf("GPU: %s\n", knn::gpu_device_name().c_str());
        std::mt19937 rng(42);
        struct Case { std::size_t n, m; const char* what; };
        const Case cases[] = {{1, 1, "single pair"},       {255, 257, "one below/above a tile"},
                              {256, 256, "exactly one tile"}, {513, 1023, "ragged, L6 tile edges"},
                              {1000, 3, "three targets"},   {3, 5000, "few queries"},
                              {4099, 7001, "medium"},        {20000, 30000, "large"}};
        bool all = true;
        for (const auto& L : knn::levels()) {
            if (!L.gpu) continue;
            for (const auto& c : cases) {
                knn::PointSet Q, T;
                random_cloud(Q, c.n, rng);
                random_cloud(T, c.m, rng);
                all = check(L.name, L.fn, Q, T, c.what) && all;
            }
            // Ties: every target duplicated; queries far outside the cloud.
            knn::PointSet Q, T, T2;
            random_cloud(T2, 700, rng);
            T.resize(1400);
            for (std::size_t j = 0; j < 1400; ++j) { T.x[j] = T2.x[j % 700]; T.y[j] = T2.y[j % 700]; T.z[j] = T2.z[j % 700]; }
            T.update_norms();
            random_cloud(Q, 900, rng, 3.0f);
            all = check(L.name, L.fn, Q, T, "duplicate targets, far queries") && all;
            // Target changes between calls: the new one must be uploaded.
            knn::PointSet A, B;
            random_cloud(A, 2000, rng);
            random_cloud(B, 3000, rng);
            all = check(L.name, L.fn, A, B, "target v1") && all;
            for (std::size_t j = 0; j < B.size(); ++j) B.x[j] += 0.3f;
            B.update_norms();
            all = check(L.name, L.fn, A, B, "same target, moved (v2)") && all;
        }
        // L4 with D larger than one 64 Mi-float chunk: 1500 x 60000 = 90 M floats.
        {
            knn::PointSet Q, T;
            random_cloud(Q, 1500, rng);
            random_cloud(T, 60000, rng);
            all = check("L4_cuda_materialised", knn::knn_l4_cuda_materialised, Q, T, "D in two chunks") && all;
        }
        std::printf("%s\n", all ? "All GPU kNN checks passed." : "GPU kNN CHECKS FAILED.");
        return all ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
