// gemm_kernels.hpp - the GEMM optimisation levels (C = A x B, row-major FP32).
//
//   L0 naive i-j-k, L1 loop interchange i-k-j, L2 cache-tiled i-k-j,
//   L3 tiled + OpenMP over output tiles + `omp simd` on 64-byte-aligned rows,
//   L4 CUDA shared-memory + register-tiled kernel (gemm_cuda.cu; only when the
//      engine is built with -DGEMM_WITH_CUDA, e.g. `make cuda`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gemm {

// ---------------------------------------------------------------------------
// Aligned, row-padded, row-major matrix
// ---------------------------------------------------------------------------

constexpr std::size_t kAlignBytes = 64;                            // one cache line
constexpr std::size_t kAlignFloats = kAlignBytes / sizeof(float);  // 16 floats

inline std::size_t round_up(std::size_t value, std::size_t multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}

// Optional page-locked (pinned) host memory for Matrix storage, so cudaMemcpy
// can DMA straight from it instead of staging through a driver bounce buffer.
// Off by default; `--pinned` turns it on in CUDA builds before any Matrix is made.
inline bool& use_pinned_host() {
    static bool on = false;
    return on;
}
#ifdef GEMM_WITH_CUDA
float* pinned_float_alloc(std::size_t count);  // gemm_cuda.cu: cudaMallocHost, zeroed
void pinned_free(float* p) noexcept;
#endif

inline float* aligned_float_alloc(std::size_t count) {
    const std::size_t bytes = round_up(std::max<std::size_t>(count * sizeof(float), kAlignBytes), kAlignBytes);
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, kAlignBytes);
    if (p == nullptr) throw std::bad_alloc();
#else
    void* p = nullptr;
    if (posix_memalign(&p, kAlignBytes, bytes) != 0) throw std::bad_alloc();
#endif
    std::memset(p, 0, bytes);
    return static_cast<float*>(p);
}

struct AlignedDeleter {
    bool pinned = false;
    void operator()(float* p) const noexcept {
#ifdef GEMM_WITH_CUDA
        if (pinned) {
            pinned_free(p);
            return;
        }
#endif
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

// Every row starts on a 64-byte boundary because the leading dimension is
// padded to a multiple of 16 floats. Padding columns are kept at zero.
class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), ld_(round_up(std::max<std::size_t>(cols, 1), kAlignFloats)),
          capacity_(rows * ld_), data_(allocate(capacity_)) {}

    // Change the shape, keeping the buffer when it is big enough. A live lens
    // refresh reuses its matrices: a fresh 30 MB allocation would be zeroed and
    // page-faulted in again on every refresh. Same shape: contents are kept.
    // New shape: the buffer is zeroed (padding columns must stay zero).
    void resize(std::size_t rows, std::size_t cols) {
        const std::size_t ld = round_up(std::max<std::size_t>(cols, 1), kAlignFloats);
        if (rows == rows_ && cols == cols_ && data_) return;
        if (rows * ld > capacity_ || !data_) {
            data_.reset();
            data_ = allocate(rows * ld);
            capacity_ = rows * ld;
        } else {
            std::memset(data_.get(), 0, rows * ld * sizeof(float));
        }
        rows_ = rows;
        cols_ = cols;
        ld_ = ld;
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t ld() const { return ld_; }
    float* data() { return data_.get(); }
    const float* data() const { return data_.get(); }
    float* row(std::size_t i) { return data_.get() + i * ld_; }
    const float* row(std::size_t i) const { return data_.get() + i * ld_; }
    float& at(std::size_t i, std::size_t j) { return data_.get()[i * ld_ + j]; }
    float at(std::size_t i, std::size_t j) const { return data_.get()[i * ld_ + j]; }
    void fill_zero() { std::memset(data_.get(), 0, rows_ * ld_ * sizeof(float)); }

private:
    using Buffer = std::unique_ptr<float, AlignedDeleter>;
    static Buffer allocate(std::size_t count) {
#ifdef GEMM_WITH_CUDA
        if (use_pinned_host()) return Buffer(pinned_float_alloc(count), AlignedDeleter{true});
#endif
        return Buffer(aligned_float_alloc(count), AlignedDeleter{false});
    }

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t ld_ = 0;
    std::size_t capacity_ = 0;  // floats allocated
    std::unique_ptr<float, AlignedDeleter> data_;
};

struct TileConfig {
    std::size_t bi = 32;   // rows of A / C per tile
    std::size_t bk = 32;   // shared (reduction) dimension per tile
    std::size_t bj = 256;  // columns of B / C per tile (multiple of 16 floats)
};

inline void check_shapes(const Matrix& A, const Matrix& B, const Matrix& C) {
    if (A.cols() != B.rows() || C.rows() != A.rows() || C.cols() != B.cols()) {
        throw std::invalid_argument("GEMM shape mismatch");
    }
}

// ---------------------------------------------------------------------------
// Level 0: naive i-j-k. The inner k loop reads B[k][j] for k = 0..K-1, i.e.
// it walks DOWN a column of a row-major matrix with a stride of ld(B) floats.
// Each step lands on a different cache line; only one float of the 64-byte
// line is used before moving on. The reduction into a scalar also prevents
// vectorisation without -ffast-math.
// ---------------------------------------------------------------------------
inline void gemm_l0_naive_ijk(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig&) {
    check_shapes(A, B, C);
    const std::size_t M = A.rows(), N = B.cols(), K = A.cols();
    const std::size_t lda = A.ld(), ldb = B.ld(), ldc = C.ld();
    const float* a = A.data();
    const float* b = B.data();
    float* c = C.data();
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                sum += a[i * lda + k] * b[k * ldb + j];
            }
            c[i * ldc + j] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Level 1: loop interchange i-k-j. A[i][k] is hoisted to a scalar and the
// inner j loop streams one row of B and one row of C with stride 1, so every
// byte of each fetched cache line is used and the loop is a vectorisable AXPY.
// ---------------------------------------------------------------------------
inline void gemm_l1_interchange_ikj(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig&) {
    check_shapes(A, B, C);
    const std::size_t M = A.rows(), N = B.cols(), K = A.cols();
    for (std::size_t i = 0; i < M; ++i) {
        float* __restrict crow = C.row(i);
        std::fill(crow, crow + N, 0.0f);
        for (std::size_t k = 0; k < K; ++k) {
            const float aik = A.at(i, k);
            const float* __restrict brow = B.row(k);
            for (std::size_t j = 0; j < N; ++j) {
                crow[j] += aik * brow[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Level 2: cache tiling. The i-k-j order is kept inside BI x BK x BJ blocks.
// For a fixed (i0, j0) output tile, the C tile (BI x BJ) stays resident while
// the k0 loop streams BK x BJ panels of B through it, so each B/C element is
// fetched from DRAM roughly once per tile instead of once per k.
// ---------------------------------------------------------------------------
inline void gemm_l2_tiled_ikj(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig& t) {
    check_shapes(A, B, C);
    const std::size_t M = A.rows(), N = B.cols(), K = A.cols();
    for (std::size_t i0 = 0; i0 < M; i0 += t.bi) {
        const std::size_t imax = std::min(i0 + t.bi, M);
        for (std::size_t j0 = 0; j0 < N; j0 += t.bj) {
            const std::size_t jmax = std::min(j0 + t.bj, N);
            for (std::size_t i = i0; i < imax; ++i) {
                std::fill(C.row(i) + j0, C.row(i) + jmax, 0.0f);
            }
            for (std::size_t k0 = 0; k0 < K; k0 += t.bk) {
                const std::size_t kmax = std::min(k0 + t.bk, K);
                for (std::size_t i = i0; i < imax; ++i) {
                    float* __restrict crow = C.row(i);
                    for (std::size_t k = k0; k < kmax; ++k) {
                        const float aik = A.at(i, k);
                        const float* __restrict brow = B.row(k);
                        for (std::size_t j = j0; j < jmax; ++j) {
                            crow[j] += aik * brow[j];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Level 3: Level 2 + OpenMP + explicit SIMD.
// Threads own disjoint output tiles (collapse over row-tiles and column-tiles)
// so there are no write races. For the image workload M is only 8, so
// parallelising over rows alone would cap the speedup at 8 threads; collapsing
// the column-tile loop gives thousands of independent tiles. Each tile starts at
// a column that is a multiple of 16 floats and every row starts 64-byte
// aligned, so `aligned(...: 64)` is a true promise to the compiler.
// ---------------------------------------------------------------------------
inline void gemm_l3_omp_simd(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig& t) {
    check_shapes(A, B, C);
    const std::ptrdiff_t M = static_cast<std::ptrdiff_t>(A.rows());
    const std::ptrdiff_t N = static_cast<std::ptrdiff_t>(B.cols());
    const std::ptrdiff_t K = static_cast<std::ptrdiff_t>(A.cols());
    const std::ptrdiff_t bi = static_cast<std::ptrdiff_t>(t.bi);
    const std::ptrdiff_t bk = static_cast<std::ptrdiff_t>(t.bk);
    const std::ptrdiff_t bj = static_cast<std::ptrdiff_t>(t.bj);
    const std::ptrdiff_t lda = static_cast<std::ptrdiff_t>(A.ld());
    const std::ptrdiff_t ldb = static_cast<std::ptrdiff_t>(B.ld());
    const std::ptrdiff_t ldc = static_cast<std::ptrdiff_t>(C.ld());
    const std::ptrdiff_t tiles_i = (M + bi - 1) / bi;
    const std::ptrdiff_t tiles_j = (N + bj - 1) / bj;
    const float* a = A.data();
    const float* b = B.data();
    float* c = C.data();

#pragma omp parallel for collapse(2) schedule(static)
    for (std::ptrdiff_t ti = 0; ti < tiles_i; ++ti) {
        for (std::ptrdiff_t tj = 0; tj < tiles_j; ++tj) {
            const std::ptrdiff_t i0 = ti * bi;
            const std::ptrdiff_t j0 = tj * bj;
            const std::ptrdiff_t imax = std::min(i0 + bi, M);
            const std::ptrdiff_t jlen = std::min(bj, N - j0);
            for (std::ptrdiff_t i = i0; i < imax; ++i) {
                float* __restrict ctile = c + i * ldc + j0;
#pragma omp simd aligned(ctile : 64)
                for (std::ptrdiff_t j = 0; j < jlen; ++j) ctile[j] = 0.0f;
            }
            for (std::ptrdiff_t k0 = 0; k0 < K; k0 += bk) {
                const std::ptrdiff_t kmax = std::min(k0 + bk, K);
                for (std::ptrdiff_t i = i0; i < imax; ++i) {
                    float* __restrict ctile = c + i * ldc + j0;
                    for (std::ptrdiff_t k = k0; k < kmax; ++k) {
                        const float aik = a[i * lda + k];
                        const float* __restrict btile = b + k * ldb + j0;
#pragma omp simd aligned(ctile, btile : 64)
                        for (std::ptrdiff_t j = 0; j < jlen; ++j) {
                            ctile[j] += aik * btile[j];
                        }
                    }
                }
            }
        }
    }
}

using GemmFn = void (*)(const Matrix&, const Matrix&, Matrix&, const TileConfig&);

struct KernelInfo {
    int level;
    const char* name;
    const char* description;
    GemmFn fn;
    bool multithreaded;
    bool gpu = false;
    bool needs_xt = true;  // takes X^T as the right-hand side (L5 reads X for both operands)
};

// ---------------------------------------------------------------------------
// Level 4 (CUDA), defined in gemm_cuda.cu. One call copies A and B to the GPU,
// runs the kernel and copies C back; gpu_last_timing() splits that call into
// host-to-device, kernel and device-to-host milliseconds (CUDA events).
// ---------------------------------------------------------------------------
struct GpuTiming {
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
};

#ifdef GEMM_WITH_CUDA
void gemm_l4_cuda_regtile(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig& t);
// Level 5: C = A * A^T only (B is ignored, may be empty). Copies A once, computes
// only the tiles on and above the diagonal and mirrors them.
void gemm_l5_cuda_syrk(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig& t);
const GpuTiming& gpu_last_timing();
std::string gpu_device_name();
constexpr bool kHaveCuda = true;
#else
constexpr bool kHaveCuda = false;
#endif

inline const std::vector<KernelInfo>& kernels() {
    static const std::vector<KernelInfo> list = {
        {0, "L0_naive_ijk", "Naive dot product, i-j-k (column stride on B)", gemm_l0_naive_ijk, false},
        {1, "L1_interchange_ikj", "Loop interchange, i-k-j (stride-1 rows)", gemm_l1_interchange_ikj, false},
        {2, "L2_tiled_ikj", "Cache-blocked i-k-j", gemm_l2_tiled_ikj, false},
        {3, "L3_omp_simd_tiled", "Tiled + OpenMP threads + omp simd (aligned)", gemm_l3_omp_simd, true},
#ifdef GEMM_WITH_CUDA
        {4, "L4_cuda_regtile", "CUDA 64x64 shared-memory tile, 4x4 outputs per thread (incl. H2D/D2H)",
         gemm_l4_cuda_regtile, false, true},
        {5, "L5_cuda_syrk", "L4 tiles reading X for both operands: X copied once, no X^T, upper tiles + mirror",
         gemm_l5_cuda_syrk, false, true, false},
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

// ---------------------------------------------------------------------------
// Verification helpers
// ---------------------------------------------------------------------------

struct ErrorStats {
    double max_abs = 0.0;
    double ref_max = 0.0;
    double rel() const { return ref_max > 0.0 ? max_abs / ref_max : max_abs; }
};

inline ErrorStats compare(const Matrix& ref, const Matrix& out) {
    ErrorStats s;
    for (std::size_t i = 0; i < ref.rows(); ++i) {
        const float* r = ref.row(i);
        const float* o = out.row(i);
        for (std::size_t j = 0; j < ref.cols(); ++j) {
            const double rv = r[j];
            const double ov = o[j];
            if (!std::isfinite(ov)) {
                s.max_abs = std::numeric_limits<double>::infinity();
                continue;
            }
            s.max_abs = std::max(s.max_abs, std::fabs(rv - ov));
            s.ref_max = std::max(s.ref_max, std::fabs(rv));
        }
    }
    return s;
}

}  // namespace gemm
