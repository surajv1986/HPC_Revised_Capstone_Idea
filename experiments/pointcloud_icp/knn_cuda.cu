// knn_cuda.cu - GPU levels of the nearest-neighbour search (see knn_kernels.hpp).
//
// The search is the GEMM  D = 1 tn^T - 2 Q T^T  (K = 3) followed by a row argmin.
//
// L4  materialised: kernel 1 writes a chunk of D (rows x M floats) to device
//     memory, kernel 2 reduces each row to its argmin. With K = 3 a D element costs
//     8 FLOPs but 8 bytes of DRAM traffic (store + reload): 1 FLOP/byte, far below
//     the GPU's ridge point (~50 FLOP/byte), so this level is bandwidth-bound by
//     construction - the GPU analogue of CPU L1.
// L5  fused: each block stages 256 target points (float4: x, y, z, |t|^2) in
//     shared memory; each thread owns one query and keeps its running minimum and
//     index in registers. D never exists. Every thread reads the same shared word
//     at the same time (broadcast, no bank conflicts).
// L6  fused + register blocking: 4 queries per thread, so one shared-memory load
//     feeds 4 distance evaluations and the loop has 4 independent dependency chains.
//
// Ties: targets are visited in increasing index order and a candidate must be
// strictly smaller, so every level returns the lowest index among equal minima.
//
// Transfers: queries go up on every call (the ICP source moves every iteration);
// the target goes up only when it changed (pointer, size or PointSet::version), so
// within one ICP run it stays resident. Index + distance come back on every call.

#include "knn_kernels.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::ostringstream os;
        os << "CUDA error in " << what << ": " << cudaGetErrorString(err);
        throw std::runtime_error(os.str());
    }
}

constexpr int TILE5 = 256;   // L5: threads per block = targets per shared tile
constexpr int THREADS6 = 128;
constexpr int QPT = 4;       // L6: queries per thread
constexpr int TILE6 = 512;   // L6: targets per shared tile

// ---------------------------------------------------------------------------
// L4 kernels
// ---------------------------------------------------------------------------
__global__ void dist_rows(int rows, int M, const float4* __restrict__ Q, const float4* __restrict__ T,
                          float* __restrict__ D, size_t ldd) {
    const int r = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || j >= M) return;
    const float4 q = Q[r];
    const float4 t = T[j];
    float dot = q.x * t.x;
    dot = fmaf(q.y, t.y, dot);
    dot = fmaf(q.z, t.z, dot);
    D[static_cast<size_t>(r) * ldd + j] = fmaf(-2.0f, dot, t.w);  // coalesced along j
}

__global__ void row_argmin(int M, const float* __restrict__ D, size_t ldd, const float4* __restrict__ Q,
                           int* __restrict__ idx, float* __restrict__ dist) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int r = blockIdx.x;
    const float* row = D + static_cast<size_t>(r) * ldd;
    float best = FLT_MAX;
    int bi = 0x7fffffff;
    for (int j = threadIdx.x; j < M; j += blockDim.x) {
        const float v = row[j];
        if (v < best) { best = v; bi = j; }   // j increases per thread: lowest index kept
    }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float v = sv[threadIdx.x + s];
            const int i = si[threadIdx.x + s];
            if (v < sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) {
                sv[threadIdx.x] = v;
                si[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        idx[r] = si[0];
        dist[r] = fmaxf(0.0f, sv[0] + Q[r].w);
    }
}

// ---------------------------------------------------------------------------
// L5 kernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(TILE5)
knn_fused(int N, int M, const float4* __restrict__ Q, const float4* __restrict__ T, int* __restrict__ idx,
          float* __restrict__ dist) {
    __shared__ float4 st[TILE5];
    const int i = blockIdx.x * TILE5 + threadIdx.x;
    const float4 q = i < N ? Q[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float best = FLT_MAX;
    int bi = 0;
    for (int t0 = 0; t0 < M; t0 += TILE5) {
        const int j = t0 + threadIdx.x;
        st[threadIdx.x] = j < M ? T[j] : make_float4(0.f, 0.f, 0.f, FLT_MAX);  // padding never wins
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < TILE5; ++k) {
            const float4 t = st[k];
            float dot = q.x * t.x;
            dot = fmaf(q.y, t.y, dot);
            dot = fmaf(q.z, t.z, dot);
            const float d = fmaf(-2.0f, dot, t.w);
            if (d < best) { best = d; bi = t0 + k; }
        }
        __syncthreads();
    }
    if (i < N) {
        idx[i] = bi;
        dist[i] = fmaxf(0.0f, best + q.w);
    }
}

// ---------------------------------------------------------------------------
// L6 kernel: queries base + threadIdx.x + m * THREADS6 (m < QPT), so loads and
// stores of Q / idx / dist stay coalesced.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS6)
knn_fused_reg(int N, int M, const float4* __restrict__ Q, const float4* __restrict__ T, int* __restrict__ idx,
              float* __restrict__ dist) {
    __shared__ float4 st[TILE6];
    const int base = blockIdx.x * (THREADS6 * QPT) + threadIdx.x;
    float qx[QPT], qy[QPT], qz[QPT], best[QPT];
    int bi[QPT];
#pragma unroll
    for (int m = 0; m < QPT; ++m) {
        const int i = base + m * THREADS6;
        const float4 q = i < N ? Q[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        qx[m] = -2.0f * q.x;   // fold the -2 into the query
        qy[m] = -2.0f * q.y;
        qz[m] = -2.0f * q.z;
        best[m] = FLT_MAX;
        bi[m] = 0;
    }
    for (int t0 = 0; t0 < M; t0 += TILE6) {
#pragma unroll
        for (int s = 0; s < TILE6 / THREADS6; ++s) {
            const int j = t0 + threadIdx.x + s * THREADS6;
            st[threadIdx.x + s * THREADS6] = j < M ? T[j] : make_float4(0.f, 0.f, 0.f, FLT_MAX);
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < TILE6; ++k) {
            const float4 t = st[k];
#pragma unroll
            for (int m = 0; m < QPT; ++m) {
                float d = fmaf(qx[m], t.x, t.w);
                d = fmaf(qy[m], t.y, d);
                d = fmaf(qz[m], t.z, d);
                if (d < best[m]) { best[m] = d; bi[m] = t0 + k; }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < QPT; ++m) {
        const int i = base + m * THREADS6;
        if (i < N) {
            const float4 q = Q[i];
            idx[i] = bi[m];
            dist[i] = fmaxf(0.0f, best[m] + q.w);
        }
    }
}

// ---------------------------------------------------------------------------
// Context: persistent buffers, resident target, events.
// ---------------------------------------------------------------------------
template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap) return;
        if (ptr) check(cudaFree(ptr), "cudaFree");
        ptr = nullptr;
        cap = 0;
        check(cudaMalloc(&ptr, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
        cap = std::max<size_t>(n, 1);
    }
};

struct Ctx {
    bool ready = false;
    DevBuf<float4> q, t;
    DevBuf<int> idx;
    DevBuf<float> dist, D;
    std::vector<float4> hq, ht;
    const float* t_key = nullptr;  // identity of the resident target
    size_t t_size = 0;
    std::uint64_t t_version = ~0ull;
    cudaEvent_t ev[4] = {};
    knn::GpuTiming last;
    void init() {
        if (ready) return;
        check(cudaFree(nullptr), "context creation");
        for (auto& e : ev) check(cudaEventCreate(&e), "cudaEventCreate");
        ready = true;
    }
};

Ctx& ctx() {
    static Ctx c;
    return c;
}

void pack(const knn::PointSet& P, std::vector<float4>& out) {
    out.resize(P.size());
    for (size_t i = 0; i < P.size(); ++i) out[i] = make_float4(P.x[i], P.y[i], P.z[i], P.n[i]);
}

// Upload queries (always) and the target (when it changed). Returns H2D bytes.
double upload(Ctx& c, const knn::PointSet& Q, const knn::PointSet& T) {
    double bytes = 0;
    pack(Q, c.hq);
    c.q.ensure(Q.size());
    check(cudaMemcpy(c.q.ptr, c.hq.data(), Q.size() * sizeof(float4), cudaMemcpyHostToDevice), "H2D queries");
    bytes += Q.size() * sizeof(float4);
    if (T.x.data() != c.t_key || T.size() != c.t_size || T.version != c.t_version) {
        pack(T, c.ht);
        c.t.ensure(T.size());
        check(cudaMemcpy(c.t.ptr, c.ht.data(), T.size() * sizeof(float4), cudaMemcpyHostToDevice), "H2D target");
        bytes += T.size() * sizeof(float4);
        c.t_key = T.x.data();
        c.t_size = T.size();
        c.t_version = T.version;
    }
    return bytes;
}

template <class Launch>
void run_level(const knn::PointSet& Q, const knn::PointSet& T, int* idx, float* d2, Launch&& launch) {
    Ctx& c = ctx();
    c.init();
    const size_t N = Q.size();
    c.idx.ensure(N);
    c.dist.ensure(N);
    check(cudaEventRecord(c.ev[0]), "event");
    const double up = upload(c, Q, T);
    check(cudaEventRecord(c.ev[1]), "event");
    double dram = 0;
    if (N > 0 && T.size() > 0) dram = launch(c, static_cast<int>(N), static_cast<int>(T.size()));
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(c.ev[2]), "event");
    check(cudaMemcpy(idx, c.idx.ptr, N * sizeof(int), cudaMemcpyDeviceToHost), "D2H idx");
    check(cudaMemcpy(d2, c.dist.ptr, N * sizeof(float), cudaMemcpyDeviceToHost), "D2H dist");
    check(cudaEventRecord(c.ev[3]), "event");
    check(cudaEventSynchronize(c.ev[3]), "sync");
    float a = 0, b = 0, d = 0;
    check(cudaEventElapsedTime(&a, c.ev[0], c.ev[1]), "elapsed");
    check(cudaEventElapsedTime(&b, c.ev[1], c.ev[2]), "elapsed");
    check(cudaEventElapsedTime(&d, c.ev[2], c.ev[3]), "elapsed");
    c.last = knn::GpuTiming{a, b, d, up, static_cast<double>(N * (sizeof(int) + sizeof(float))), dram};
}

}  // namespace

namespace knn {

void knn_l4_cuda_materialised(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    run_level(Q, T, idx, d2, [](Ctx& c, int N, int M) {
        // Rows per chunk: D chunk of at most 64 Mi floats (256 MB), far larger than the GPU's L2,
        // so the store/reload really goes to DRAM.
        const size_t ldd = static_cast<size_t>(M);
        const int rows = static_cast<int>(std::max<size_t>(1, std::min<size_t>({size_t(N), (size_t(64) << 20) / ldd, 65535})));
        c.D.ensure(static_cast<size_t>(rows) * ldd);
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int rr = std::min(rows, N - r0);
            dist_rows<<<dim3((M + 255) / 256, rr), 256>>>(rr, M, c.q.ptr + r0, c.t.ptr, c.D.ptr, ldd);
            row_argmin<<<rr, 256>>>(M, c.D.ptr, ldd, c.q.ptr + r0, c.idx.ptr + r0, c.dist.ptr + r0);
        }
        // D written once and read once; the target is re-read for every row (from L2).
        return 8.0 * double(N) * double(M);
    });
}

void knn_l5_cuda_fused(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    run_level(Q, T, idx, d2, [](Ctx& c, int N, int M) {
        const int blocks = (N + TILE5 - 1) / TILE5;
        knn_fused<<<blocks, TILE5>>>(N, M, c.q.ptr, c.t.ptr, c.idx.ptr, c.dist.ptr);
        return double(blocks) * M * 16.0 + N * 24.0;  // target re-read once per block
    });
}

void knn_l6_cuda_fused_reg(const PointSet& Q, const PointSet& T, int* idx, float* d2) {
    run_level(Q, T, idx, d2, [](Ctx& c, int N, int M) {
        const int per_block = THREADS6 * QPT;
        const int blocks = (N + per_block - 1) / per_block;
        knn_fused_reg<<<blocks, THREADS6>>>(N, M, c.q.ptr, c.t.ptr, c.idx.ptr, c.dist.ptr);
        return double(blocks) * M * 16.0 + N * 24.0;
    });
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

}  // namespace knn
