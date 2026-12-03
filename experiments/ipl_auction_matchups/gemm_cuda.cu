// gemm_cuda.cu - Level 4: CUDA shared-memory + register-tiled SGEMM (C = A x B, row-major FP32).
//
// Each 16 x 16 thread block computes a 64 x 64 tile of C. The K dimension is walked in
// steps of BK = 16: the block copies a 64 x 16 panel of A and a 16 x 64 panel of B into
// shared memory with coalesced loads, then every thread accumulates a 4 x 4 grid of
// outputs held in registers.
//
// Why this is faster than one-thread-per-output and the plain 16 x 16 shared-memory tile:
//   - register tiling: each thread loads 4 A values + 4 B values from shared memory per k
//     step and does 16 FMAs, so shared-memory traffic per FLOP drops 4x;
//   - a 64 x 64 block tile means every float fetched from DRAM is reused 64 times (the
//     16 x 16 tile reuses it 16 times), which raises arithmetic intensity by 4x;
//   - thread (tx, ty) owns rows ty + 16m and columns tx + 16n (strided, not contiguous),
//     so a warp reads 16 consecutive Bs words (no bank conflicts), reads As as a
//     broadcast, and writes C with 16-wide coalesced stores;
//   - As has one padding column (BK + 1) so the transposed-pattern store has no bank
//     conflicts either.
//
// Rectangular shapes and sizes that are not multiples of the tile are handled with
// bounds checks on load (zero fill) and on store; no host-side padding is needed.
//
// Timing: one call = H2D(A, B) + kernel + D2H(C), the cost a live lens refresh pays
// because X changes with every lens. CUDA events split it into three parts, available
// through gemm::gpu_last_timing(). Device buffers persist between calls and only grow,
// so cudaMalloc is not inside the timed refresh after the warm-up call.

#include "gemm_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

constexpr int BM = 64;   // rows of C per block
constexpr int BN = 64;   // columns of C per block
constexpr int BK = 16;   // K step per shared-memory panel
constexpr int TX = 16;   // threads per block in x (columns)
constexpr int TY = 16;   // threads per block in y (rows)
constexpr int TM = BM / TY;  // 4 outputs per thread in rows
constexpr int TN = BN / TX;  // 4 outputs per thread in columns
constexpr int THREADS = TX * TY;

static_assert((BM * BK) % THREADS == 0, "A panel must split evenly over the block");
static_assert((BK * BN) % THREADS == 0, "B panel must split evenly over the block");

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::ostringstream os;
        os << "CUDA error in " << what << ": " << cudaGetErrorString(err);
        throw std::runtime_error(os.str());
    }
}

__global__ void __launch_bounds__(THREADS)
sgemm_regtile(int M, int N, int K, const float* __restrict__ A, int lda, const float* __restrict__ B, int ldb,
              float* __restrict__ C, int ldc) {
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TX + tx;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A panel, BM x BK: 16 consecutive threads read one row segment of A.
#pragma unroll
        for (int p = 0; p < (BM * BK) / THREADS; ++p) {
            const int r = tid / BK + p * (THREADS / BK);
            const int c = tid % BK;
            const int gr = row0 + r;
            const int gc = k0 + c;
            As[r][c] = (gr < M && gc < K) ? A[static_cast<size_t>(gr) * lda + gc] : 0.0f;
        }
        // B panel, BK x BN: 64 consecutive threads read one full row segment of B.
#pragma unroll
        for (int p = 0; p < (BK * BN) / THREADS; ++p) {
            const int r = tid / BN + p * (THREADS / BN);
            const int c = tid % BN;
            const int gr = k0 + r;
            const int gc = col0 + c;
            Bs[r][c] = (gr < K && gc < N) ? B[static_cast<size_t>(gr) * ldb + gc] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int m = 0; m < TM; ++m) a[m] = As[ty + m * TY][k];
#pragma unroll
            for (int n = 0; n < TN; ++n) b[n] = Bs[k][tx + n * TX];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int r = row0 + ty + m * TY;
        if (r >= M) continue;
#pragma unroll
        for (int n = 0; n < TN; ++n) {
            const int c = col0 + tx + n * TX;
            if (c < N) C[static_cast<size_t>(r) * ldc + c] = acc[m][n];
        }
    }
}

// ---------------------------------------------------------------------------
// Level 5: S = X * X^T without X^T.
//
// Same 64 x 64 x 16 tiling and 4 x 4 register tile as L4, with two changes that
// use the structure of the auction GEMM:
//   - the right-hand panel is read from X itself (rows col0.., the same coalesced
//     row-segment loads as the A panel) into Bs[BN][BK + 1], so the host never
//     builds X^T and only X crosses PCIe (half the H2D bytes of L4);
//   - S is symmetric, so the grid only covers tiles with by <= bx (about half the
//     FLOPs). An off-diagonal tile also writes its transpose: it goes through a
//     padded shared-memory tile so the mirrored stores stay coalesced.
// Bank check: Bs[tx + 16n][k] has stride 17 words across tx, so 16 lanes hit 16
// different banks (the two ty values in a warp read the same words: broadcast).
// ---------------------------------------------------------------------------
static_assert(BM == BN, "the symmetric kernel needs square tiles");

__global__ void __launch_bounds__(THREADS)
ssyrk_regtile(int M, int K, const float* __restrict__ A, int lda, float* __restrict__ C, int ldc, int nb) {
    __shared__ float As[BM][BK + 1];
    __shared__ float Bs[BN][BK + 1];
    __shared__ float T[BM][BN + 1];

    // Linear block id -> upper-triangular tile (by <= bx); nb <= a few dozen.
    int t = blockIdx.x, by = 0;
    while (t >= nb - by) {
        t -= nb - by;
        ++by;
    }
    const int bx = by + t;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TX + tx;
    const int row0 = by * BM;
    const int col0 = bx * BN;

    float acc[TM][TN];
#pragma unroll
    for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) acc[m][n] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Both panels are BM x BK row segments of A: 16 consecutive threads read 64 bytes.
#pragma unroll
        for (int p = 0; p < (BM * BK) / THREADS; ++p) {
            const int r = tid / BK + p * (THREADS / BK);
            const int c = tid % BK;
            const int gc = k0 + c;
            const int ga = row0 + r;
            const int gb = col0 + r;
            As[r][c] = (ga < M && gc < K) ? A[static_cast<size_t>(ga) * lda + gc] : 0.0f;
            Bs[r][c] = (gb < M && gc < K) ? A[static_cast<size_t>(gb) * lda + gc] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int m = 0; m < TM; ++m) a[m] = As[ty + m * TY][k];
#pragma unroll
            for (int n = 0; n < TN; ++n) b[n] = Bs[tx + n * TX][k];
#pragma unroll
            for (int m = 0; m < TM; ++m)
#pragma unroll
                for (int n = 0; n < TN; ++n) acc[m][n] = fmaf(a[m], b[n], acc[m][n]);
        }
        __syncthreads();
    }

    // Tile (by, bx) as computed.
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int r = row0 + ty + m * TY;
        if (r >= M) continue;
#pragma unroll
        for (int n = 0; n < TN; ++n) {
            const int c = col0 + tx + n * TX;
            if (c < M) C[static_cast<size_t>(r) * ldc + c] = acc[m][n];
        }
    }
    if (bx == by) return;  // block-uniform: no thread is left waiting at the barrier

    // Mirror tile (bx, by): stage in shared memory, then write rows of the
    // transpose with consecutive threads on consecutive columns.
#pragma unroll
    for (int m = 0; m < TM; ++m)
#pragma unroll
        for (int n = 0; n < TN; ++n) T[ty + m * TY][tx + n * TX] = acc[m][n];
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += THREADS) {
        const int i = idx / BM;  // tile column -> output row col0 + i
        const int j = idx % BM;  // tile row    -> output column row0 + j
        const int r = col0 + i;
        const int c = row0 + j;
        if (r < M && c < M) C[static_cast<size_t>(r) * ldc + c] = T[j][i];
    }
}

struct DeviceBuffer {
    float* ptr = nullptr;
    size_t capacity = 0;  // floats
    void ensure(size_t floats) {
        if (floats <= capacity) return;
        if (ptr != nullptr) check(cudaFree(ptr), "cudaFree");
        ptr = nullptr;
        capacity = 0;
        check(cudaMalloc(&ptr, floats * sizeof(float)), "cudaMalloc");
        capacity = floats;
    }
};

struct GpuContext {
    DeviceBuffer a, b, c;
    cudaEvent_t ev[4] = {};
    bool ready = false;
    gemm::GpuTiming last;

    void init() {
        if (ready) return;
        check(cudaFree(nullptr), "context creation");
        for (auto& e : ev) check(cudaEventCreate(&e), "cudaEventCreate");
        ready = true;
    }
};

GpuContext& ctx() {
    static GpuContext g;  // device memory is released by the driver at process exit
    return g;
}

int as_int(size_t v, const char* what) {
    if (v > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("GPU GEMM: dimension too large: ") + what);
    }
    return static_cast<int>(v);
}

}  // namespace

namespace gemm {

void gemm_l4_cuda_regtile(const Matrix& A, const Matrix& B, Matrix& C, const TileConfig&) {
    check_shapes(A, B, C);
    GpuContext& g = ctx();
    g.init();

    const int M = as_int(A.rows(), "M");
    const int N = as_int(B.cols(), "N");
    const int K = as_int(A.cols(), "K");
    const size_t a_floats = A.rows() * A.ld();
    const size_t b_floats = B.rows() * B.ld();
    const size_t c_floats = C.rows() * C.ld();
    g.a.ensure(a_floats);
    g.b.ensure(b_floats);
    g.c.ensure(c_floats);

    // Host buffers are pageable (posix_memalign); the copy is staged by the driver.
    check(cudaEventRecord(g.ev[0]), "cudaEventRecord");
    check(cudaMemcpy(g.a.ptr, A.data(), a_floats * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
    check(cudaMemcpy(g.b.ptr, B.data(), b_floats * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
    check(cudaEventRecord(g.ev[1]), "cudaEventRecord");

    const dim3 block(TX, TY);
    const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    if (M > 0 && N > 0) {
        sgemm_regtile<<<grid, block>>>(M, N, K, g.a.ptr, as_int(A.ld(), "lda"), g.b.ptr, as_int(B.ld(), "ldb"),
                                       g.c.ptr, as_int(C.ld(), "ldc"));
        check(cudaGetLastError(), "kernel launch");
    }
    check(cudaEventRecord(g.ev[2]), "cudaEventRecord");

    // Copy only the N valid columns of each row, so the host's zero padding columns stay zero.
    check(cudaMemcpy2D(C.data(), C.ld() * sizeof(float), g.c.ptr, C.ld() * sizeof(float),
                       C.cols() * sizeof(float), C.rows(), cudaMemcpyDeviceToHost),
          "D2H C");
    check(cudaEventRecord(g.ev[3]), "cudaEventRecord");
    check(cudaEventSynchronize(g.ev[3]), "cudaEventSynchronize");

    float h2d = 0, kern = 0, d2h = 0;
    check(cudaEventElapsedTime(&h2d, g.ev[0], g.ev[1]), "elapsed h2d");
    check(cudaEventElapsedTime(&kern, g.ev[1], g.ev[2]), "elapsed kernel");
    check(cudaEventElapsedTime(&d2h, g.ev[2], g.ev[3]), "elapsed d2h");
    g.last = GpuTiming{h2d, kern, d2h};
}

void gemm_l5_cuda_syrk(const Matrix& A, const Matrix& /*B: unused, X^T is not needed*/, Matrix& C,
                       const TileConfig&) {
    if (C.rows() != A.rows() || C.cols() != A.rows()) {
        throw std::invalid_argument("L5 computes A * A^T: C must be rows(A) x rows(A)");
    }
    GpuContext& g = ctx();
    g.init();

    const int M = as_int(A.rows(), "M");
    const int K = as_int(A.cols(), "K");
    const size_t a_floats = A.rows() * A.ld();
    const size_t c_floats = C.rows() * C.ld();
    g.a.ensure(a_floats);
    g.c.ensure(c_floats);

    check(cudaEventRecord(g.ev[0]), "cudaEventRecord");
    check(cudaMemcpy(g.a.ptr, A.data(), a_floats * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
    check(cudaEventRecord(g.ev[1]), "cudaEventRecord");

    const int nb = (M + BM - 1) / BM;
    if (M > 0) {
        const dim3 block(TX, TY);
        const dim3 grid(static_cast<unsigned>(nb) * static_cast<unsigned>(nb + 1) / 2);
        ssyrk_regtile<<<grid, block>>>(M, K, g.a.ptr, as_int(A.ld(), "lda"), g.c.ptr, as_int(C.ld(), "ldc"), nb);
        check(cudaGetLastError(), "kernel launch");
    }
    check(cudaEventRecord(g.ev[2]), "cudaEventRecord");

    check(cudaMemcpy2D(C.data(), C.ld() * sizeof(float), g.c.ptr, C.ld() * sizeof(float),
                       C.cols() * sizeof(float), C.rows(), cudaMemcpyDeviceToHost),
          "D2H C");
    check(cudaEventRecord(g.ev[3]), "cudaEventRecord");
    check(cudaEventSynchronize(g.ev[3]), "cudaEventSynchronize");

    float h2d = 0, kern = 0, d2h = 0;
    check(cudaEventElapsedTime(&h2d, g.ev[0], g.ev[1]), "elapsed h2d");
    check(cudaEventElapsedTime(&kern, g.ev[1], g.ev[2]), "elapsed kernel");
    check(cudaEventElapsedTime(&d2h, g.ev[2], g.ev[3]), "elapsed d2h");
    g.last = GpuTiming{h2d, kern, d2h};
}

float* pinned_float_alloc(std::size_t count) {
    const size_t bytes = std::max<size_t>(count * sizeof(float), 64);
    void* p = nullptr;
    check(cudaMallocHost(&p, bytes), "cudaMallocHost (pinned host buffer)");
    std::memset(p, 0, bytes);
    return static_cast<float*>(p);
}

void pinned_free(float* p) noexcept {
    if (p != nullptr) cudaFreeHost(p);
}

const GpuTiming& gpu_last_timing() { return ctx().last; }

std::string gpu_device_name() {
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, dev), "cudaGetDeviceProperties");
    std::ostringstream os;
    os << p.name << " (sm_" << p.major << p.minor << ", " << p.multiProcessorCount << " SMs, "
       << (p.totalGlobalMem >> 20) << " MiB)";
    return os.str();
}

}  // namespace gemm
