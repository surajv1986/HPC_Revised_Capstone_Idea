// knn_kernels.hpp - nearest-neighbour search between two 3D point clouds, written
// as the same matrix flow as the capstone's GEMM levels.
//
// For query q and target t,   |q - t|^2 = |q|^2 + |t|^2 - 2 q.t
// so all pairwise squared distances are D = qn 1^T + 1 tn^T - 2 Q T^T: a GEMM with
// an inner dimension of only K = 3, followed by a row-wise argmin. The nearest
// neighbour of q only needs  argmin_j ( |t_j|^2 - 2 q.t_j )  (|q|^2 is constant
// per row), i.e. 8 FLOPs per pair: 3 multiplies + 2 adds for q.t, one scale and
// one add, plus a compare.
//
// Because K = 3 there is almost no reuse along K: a GEMM that writes D to memory
// moves 4 bytes per 8 FLOPs and is bandwidth-bound, while a kernel that keeps the
// running minimum in registers ("argmin epilogue", never writing D) is
// compute-bound. That contrast is the point of this experiment.
//
// CPU levels (this file):
//   L0  naive: AoS points, difference formula, scalar argmin, 1 thread
//   L1  GEMM formulation: a block of D (16 rows x M) materialised with the i-k-j
//       expansion (vectorised), then a row argmin, 1 thread
//   L2  fused + tiled: targets in SoA tiles that stay in cache, SIMD min over a
//       tile, index recovered only when the tile improves the best, 1 thread
//   L3  L2 + OpenMP over queries
// GPU levels (knn_cuda.cu): L4 materialised D on the GPU, L5 fused (shared-memory
// target tiles, one query per thread), L6 fused + 4 queries per thread.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace knn {

// Structure-of-arrays cloud with the squared norms the expansion needs.
// `version` changes whenever the coordinates change, so a GPU level can keep an
// unchanged target resident on the device between calls (the ICP target model
// never moves; only the source scan does).
struct PointSet {
    std::vector<float> x, y, z, n;  // n = x^2 + y^2 + z^2
    std::uint64_t version = 0;
    std::size_t size() const { return x.size(); }
    void resize(std::size_t m) { x.resize(m); y.resize(m); z.resize(m); n.resize(m); }
    void update_norms() {
        for (std::size_t i = 0; i < size(); ++i) n[i] = x[i] * x[i] + y[i] * y[i] + z[i] * z[i];
        ++version;
    }
};

using KnnFn = void (*)(const PointSet& Q, const PointSet& T, int* idx, float* d2);

constexpr double kFlopPerPair = 8.0;

// ---------------------------------------------------------------------------
// Level 0: what one writes first. Points as interleaved x,y,z triples, the
// difference formula, and an argmin with a branch: nothing vectorises.
// ---------------------------------------------------------------------------
inline void knn_l0_naive(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    const std::size_t N = Q.size(), M = T.size();
    std::vector<float> aos(3 * M);
    for (std::size_t j = 0; j < M; ++j) { aos[3 * j] = T.x[j]; aos[3 * j + 1] = T.y[j]; aos[3 * j + 2] = T.z[j]; }
    for (std::size_t i = 0; i < N; ++i) {
        const float qx = Q.x[i], qy = Q.y[i], qz = Q.z[i];
        float best = std::numeric_limits<float>::infinity();
        int bi = -1;
        for (std::size_t j = 0; j < M; ++j) {
            const float dx = qx - aos[3 * j], dy = qy - aos[3 * j + 1], dz = qz - aos[3 * j + 2];
            const float d = dx * dx + dy * dy + dz * dz;
            if (d < best) { best = d; bi = static_cast<int>(j); }
        }
        idx[i] = bi;
        d2[i] = best;
    }
}

// ---------------------------------------------------------------------------
// Level 1: the GEMM formulation, literally. For a block of R query rows, write
// D[r][j] = |t_j|^2 - 2 q_r.t_j with the i-k-j loop (stride-1 over j, vectorised
// AXPY per k), then scan each row for its minimum. D is R x M floats (16 x 200 k
// = 12.8 MB), far larger than L2, so every pair costs a store and a reload.
// ---------------------------------------------------------------------------
inline void knn_l1_gemm_rows(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    const std::size_t N = Q.size(), M = T.size();
    constexpr std::size_t R = 16;
    std::vector<float> D(R * M);
    for (std::size_t i0 = 0; i0 < N; i0 += R) {
        const std::size_t rows = std::min(R, N - i0);
        for (std::size_t r = 0; r < rows; ++r) {
            float* __restrict d = D.data() + r * M;
            const float* __restrict tn = T.n.data();
            for (std::size_t j = 0; j < M; ++j) d[j] = tn[j];
            const float k3[3] = {-2.f * Q.x[i0 + r], -2.f * Q.y[i0 + r], -2.f * Q.z[i0 + r]};
            const float* cols[3] = {T.x.data(), T.y.data(), T.z.data()};
            for (int k = 0; k < 3; ++k) {
                const float a = k3[k];
                const float* __restrict b = cols[k];
#pragma omp simd
                for (std::size_t j = 0; j < M; ++j) d[j] += a * b[j];
            }
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const float* d = D.data() + r * M;
            float best = std::numeric_limits<float>::infinity();
            int bi = -1;
            for (std::size_t j = 0; j < M; ++j)
                if (d[j] < best) { best = d[j]; bi = static_cast<int>(j); }
            idx[i0 + r] = bi;
            d2[i0 + r] = std::max(0.f, best + Q.n[i0 + r]);
        }
    }
}

// ---------------------------------------------------------------------------
// Level 2/3: fused. Targets are visited in tiles of TILE points (4 x 4 KiB of
// SoA data, resident in L1/L2 while a block of queries walks over them). For
// each query and tile, a SIMD min-reduction gives the tile's best value; only if
// it beats the running best is the tile scanned again for the index (rare once
// a good candidate is known). D is never stored.
// ---------------------------------------------------------------------------
namespace detail {
constexpr std::size_t TILE = 1024;   // targets per tile
constexpr std::size_t QB = 64;       // queries per block sharing a tile

inline void fused_block(const PointSet& Q, const PointSet& T, std::size_t q0, std::size_t q1, int* idx, float* d2) {
    const std::size_t M = T.size();
    float best[QB];
    int bidx[QB];
    alignas(64) float dt[TILE];
    for (std::size_t q = q0; q < q1; ++q) { best[q - q0] = std::numeric_limits<float>::infinity(); bidx[q - q0] = -1; }
    for (std::size_t j0 = 0; j0 < M; j0 += TILE) {
        const std::size_t j1 = std::min(M, j0 + TILE);
        const float* __restrict tx = T.x.data() + j0;
        const float* __restrict ty = T.y.data() + j0;
        const float* __restrict tz = T.z.data() + j0;
        const float* __restrict tn = T.n.data() + j0;
        const std::size_t len = j1 - j0;
        for (std::size_t q = q0; q < q1; ++q) {
            const float ax = -2.f * Q.x[q], ay = -2.f * Q.y[q], az = -2.f * Q.z[q];
            float m = std::numeric_limits<float>::infinity();
            // dt is one tile row of D (4 KiB, stays in L1); the index scan reads the
            // same stored values, so the equality test is exact.
#pragma omp simd reduction(min : m)
            for (std::size_t j = 0; j < len; ++j) {
                dt[j] = tn[j] + ax * tx[j] + ay * ty[j] + az * tz[j];
                m = std::min(m, dt[j]);
            }
            if (m < best[q - q0]) {
                for (std::size_t j = 0; j < len; ++j)
                    if (dt[j] == m) { bidx[q - q0] = static_cast<int>(j0 + j); break; }
                best[q - q0] = m;
            }
        }
    }
    for (std::size_t q = q0; q < q1; ++q) {
        idx[q] = bidx[q - q0];
        d2[q] = std::max(0.f, best[q - q0] + Q.n[q]);
    }
}
}  // namespace detail

inline void knn_l2_fused_tiled(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    for (std::size_t q0 = 0; q0 < Q.size(); q0 += detail::QB)
        detail::fused_block(Q, T, q0, std::min(Q.size(), q0 + detail::QB), idx, d2);
}

inline void knn_l3_fused_omp(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    const std::ptrdiff_t nb = static_cast<std::ptrdiff_t>((Q.size() + detail::QB - 1) / detail::QB);
#pragma omp parallel for schedule(dynamic, 4)
    for (std::ptrdiff_t b = 0; b < nb; ++b) {
        const std::size_t q0 = static_cast<std::size_t>(b) * detail::QB;
        detail::fused_block(Q, T, q0, std::min(Q.size(), q0 + detail::QB), idx, d2);
    }
}

// ---------------------------------------------------------------------------
// GPU levels (knn_cuda.cu). One call = H2D of the queries (and of the target
// only when it changed: it stays resident across ICP iterations) + kernel(s) +
// D2H of index and distance. gpu_last_timing() splits that call.
// ---------------------------------------------------------------------------
struct GpuTiming {
    double h2d_ms = 0, kernel_ms = 0, d2h_ms = 0;
    double h2d_bytes = 0, d2h_bytes = 0, dram_model_bytes = 0;  // modelled device-memory traffic of the kernel(s)
};

#ifdef KNN_WITH_CUDA
void knn_l4_cuda_materialised(const PointSet& Q, const PointSet& T, int* idx, float* d2);
void knn_l5_cuda_fused(const PointSet& Q, const PointSet& T, int* idx, float* d2);
void knn_l6_cuda_fused_reg(const PointSet& Q, const PointSet& T, int* idx, float* d2);
const GpuTiming& gpu_last_timing();
std::string gpu_device_name();
constexpr bool kHaveCuda = true;
#else
constexpr bool kHaveCuda = false;
#endif

struct LevelInfo {
    int level;
    const char* name;
    const char* description;
    KnnFn fn;
    bool multithreaded;
    bool gpu;
};

inline const std::vector<LevelInfo>& levels() {
    static const std::vector<LevelInfo> list = {
        {0, "L0_naive", "AoS, difference formula, scalar argmin (1 thread)", knn_l0_naive, false, false},
        {1, "L1_gemm_rows", "GEMM expansion, D block materialised then argmin (1 thread)", knn_l1_gemm_rows, false, false},
        {2, "L2_fused_tiled", "fused distance + argmin over cached SoA tiles, SIMD (1 thread)", knn_l2_fused_tiled, false, false},
        {3, "L3_fused_omp", "L2 + OpenMP over query blocks", knn_l3_fused_omp, true, false},
#ifdef KNN_WITH_CUDA
        {4, "L4_cuda_materialised", "GPU: D chunk written to device memory, then row argmin", knn_l4_cuda_materialised, false, true},
        {5, "L5_cuda_fused", "GPU: shared-memory target tiles, argmin in registers, 1 query/thread", knn_l5_cuda_fused, false, true},
        {6, "L6_cuda_fused_reg", "GPU: L5 + 4 queries per thread (register blocking)", knn_l6_cuda_fused_reg, false, true},
#endif
    };
    return list;
}

inline int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // namespace knn
