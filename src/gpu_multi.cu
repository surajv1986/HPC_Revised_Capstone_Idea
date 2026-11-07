#include "gpu_multi.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace matmul {
namespace {

constexpr unsigned kTile = 16;
using Clock = std::chrono::steady_clock;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

template <unsigned Tile>
__global__ void tiled_matmul_rect(const float* a, const float* b, float* c,
                                  std::size_t m, std::size_t k_dim, std::size_t p) {
    __shared__ float as[Tile][Tile];
    __shared__ float bs[Tile][Tile];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * Tile + ty;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * Tile + tx;
    const std::size_t tile_count = k_dim / Tile + (k_dim % Tile != 0);
    float sum = 0.0f;

    for (std::size_t q = 0; q < tile_count; ++q) {
        const std::size_t a_col = q * Tile + tx;
        const std::size_t b_row = q * Tile + ty;
        as[ty][tx] = (row < m && a_col < k_dim) ? a[row * k_dim + a_col] : 0.0f;
        bs[ty][tx] = (b_row < k_dim && col < p) ? b[b_row * p + col] : 0.0f;
        __syncthreads();

        for (unsigned k = 0; k < Tile; ++k) {
            sum += as[ty][k] * bs[k][tx];
        }
        __syncthreads();
    }
    if (row < m && col < p) c[row * p + col] = sum;
}

}  // namespace

struct MultiGpuRunner::Impl {
    std::size_t n;
    std::size_t m0;
    std::size_t m1;
    const float* host_a;
    const float* host_b;

    // Device 0 resources
    float* d_a0 = nullptr;
    float* d_b0 = nullptr;
    float* d_c0 = nullptr;
    cudaStream_t stream0 = nullptr;
    cudaEvent_t start0 = nullptr;
    cudaEvent_t stop0 = nullptr;
    dim3 grid0;

    // Device 1 resources
    float* d_a1 = nullptr;
    float* d_b1 = nullptr;
    float* d_c1 = nullptr;
    cudaStream_t stream1 = nullptr;
    cudaEvent_t start1 = nullptr;
    cudaEvent_t stop1 = nullptr;
    dim3 grid1;

    double setup_duration_ms = 0.0;
    std::string name;
    int runtime = 0;
    int driver = 0;

    Impl(std::size_t size, int tile, const float* input_a, const float* input_b)
        : n(size), m0(size / 2), m1(size - size / 2), host_a(input_a), host_b(input_b) {
        const auto begin = Clock::now();
        if (tile != static_cast<int>(kTile)) {
            throw std::invalid_argument("Multi-GPU profile requires --tile 16");
        }
        if (n == 0 || input_a == nullptr || input_b == nullptr) {
            throw std::invalid_argument("Multi-GPU inputs require n > 0 and non-null buffers");
        }
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < 2) {
            throw std::runtime_error("Dual-GPU (cuda-multi) requires at least 2 CUDA-capable devices; found: " +
                                     std::to_string(count));
        }

        cudaDeviceProp prop0{}, prop1{};
        check_cuda(cudaGetDeviceProperties(&prop0, 0), "cudaGetDeviceProperties(0)");
        check_cuda(cudaGetDeviceProperties(&prop1, 1), "cudaGetDeviceProperties(1)");
        name = std::string(prop0.name) + " + " + std::string(prop1.name);

        check_cuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        check_cuda(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");

        // Calculate grids for rectangular tiles (16x16)
        const auto cols_b = n / kTile + (n % kTile != 0);
        const auto rows_c0 = m0 / kTile + (m0 % kTile != 0);
        const auto rows_c1 = m1 / kTile + (m1 % kTile != 0);
        grid0 = dim3(static_cast<unsigned>(cols_b), static_cast<unsigned>(rows_c0));
        grid1 = dim3(static_cast<unsigned>(cols_b), static_cast<unsigned>(rows_c1));

        // Initialize Device 0
        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        check_cuda(cudaMalloc(&d_a0, m0 * n * sizeof(float)), "cudaMalloc(d_a0)");
        check_cuda(cudaMalloc(&d_b0, n * n * sizeof(float)), "cudaMalloc(d_b0)");
        check_cuda(cudaMalloc(&d_c0, m0 * n * sizeof(float)), "cudaMalloc(d_c0)");
        check_cuda(cudaStreamCreate(&stream0), "cudaStreamCreate(stream0)");
        check_cuda(cudaEventCreate(&start0), "cudaEventCreate(start0)");
        check_cuda(cudaEventCreate(&stop0), "cudaEventCreate(stop0)");
        check_cuda(cudaMemcpyAsync(d_a0, host_a, m0 * n * sizeof(float), cudaMemcpyHostToDevice, stream0),
                   "initial A0 H2D copy");
        check_cuda(cudaMemcpyAsync(d_b0, host_b, n * n * sizeof(float), cudaMemcpyHostToDevice, stream0),
                   "initial B0 H2D copy");

        // Initialize Device 1
        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        check_cuda(cudaMalloc(&d_a1, m1 * n * sizeof(float)), "cudaMalloc(d_a1)");
        check_cuda(cudaMalloc(&d_b1, n * n * sizeof(float)), "cudaMalloc(d_b1)");
        check_cuda(cudaMalloc(&d_c1, m1 * n * sizeof(float)), "cudaMalloc(d_c1)");
        check_cuda(cudaStreamCreate(&stream1), "cudaStreamCreate(stream1)");
        check_cuda(cudaEventCreate(&start1), "cudaEventCreate(start1)");
        check_cuda(cudaEventCreate(&stop1), "cudaEventCreate(stop1)");
        check_cuda(cudaMemcpyAsync(d_a1, host_a + m0 * n, m1 * n * sizeof(float), cudaMemcpyHostToDevice, stream1),
                   "initial A1 H2D copy");
        check_cuda(cudaMemcpyAsync(d_b1, host_b, n * n * sizeof(float), cudaMemcpyHostToDevice, stream1),
                   "initial B1 H2D copy");

        // Sync setup on both devices
        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        check_cuda(cudaStreamSynchronize(stream0), "stream0 initial sync");
        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        check_cuda(cudaStreamSynchronize(stream1), "stream1 initial sync");

        setup_duration_ms = elapsed_ms(begin, Clock::now());
    }

    ~Impl() {
        if (d_a0) { cudaSetDevice(0); cudaFree(d_a0); cudaFree(d_b0); cudaFree(d_c0); }
        if (stream0) { cudaSetDevice(0); cudaStreamDestroy(stream0); }
        if (start0) { cudaSetDevice(0); cudaEventDestroy(start0); cudaEventDestroy(stop0); }

        if (d_a1) { cudaSetDevice(1); cudaFree(d_a1); cudaFree(d_b1); cudaFree(d_c1); }
        if (stream1) { cudaSetDevice(1); cudaStreamDestroy(stream1); }
        if (start1) { cudaSetDevice(1); cudaEventDestroy(start1); cudaEventDestroy(stop1); }
    }

    MultiGpuTimings run(float* output) {
        if (output == nullptr) throw std::invalid_argument("Multi-GPU output buffer is null");
        const dim3 block(kTile, kTile);

        // Scope 1: Resident kernel execution across both GPUs concurrently
        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        check_cuda(cudaEventRecord(start0, stream0), "cudaEventRecord(start0)");
        tiled_matmul_rect<kTile><<<grid0, block, 0, stream0>>>(d_a0, d_b0, d_c0, m0, n, n);
        check_cuda(cudaEventRecord(stop0, stream0), "cudaEventRecord(stop0)");

        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        check_cuda(cudaEventRecord(start1, stream1), "cudaEventRecord(start1)");
        tiled_matmul_rect<kTile><<<grid1, block, 0, stream1>>>(d_a1, d_b1, d_c1, m1, n, n);
        check_cuda(cudaEventRecord(stop1, stream1), "cudaEventRecord(stop1)");

        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        check_cuda(cudaEventSynchronize(stop0), "cudaEventSynchronize(stop0)");
        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        check_cuda(cudaEventSynchronize(stop1), "cudaEventSynchronize(stop1)");

        float time0 = 0.0f, time1 = 0.0f;
        check_cuda(cudaEventElapsedTime(&time0, start0, stop0), "cudaEventElapsedTime(0)");
        check_cuda(cudaEventElapsedTime(&time1, start1, stop1), "cudaEventElapsedTime(1)");
        double kernel_duration_ms = static_cast<double>(std::max(time0, time1));

        // Scope 2: Transfer-inclusive operation (concurrent transfers + kernel + D2H)
        const auto begin_op = Clock::now();
        std::thread t0([&]() {
            cudaSetDevice(0);
            cudaMemcpyAsync(d_a0, host_a, m0 * n * sizeof(float), cudaMemcpyHostToDevice, stream0);
            cudaMemcpyAsync(d_b0, host_b, n * n * sizeof(float), cudaMemcpyHostToDevice, stream0);
            tiled_matmul_rect<kTile><<<grid0, block, 0, stream0>>>(d_a0, d_b0, d_c0, m0, n, n);
            cudaMemcpyAsync(output, d_c0, m0 * n * sizeof(float), cudaMemcpyDeviceToHost, stream0);
            cudaStreamSynchronize(stream0);
        });

        std::thread t1([&]() {
            cudaSetDevice(1);
            cudaMemcpyAsync(d_a1, host_a + m0 * n, m1 * n * sizeof(float), cudaMemcpyHostToDevice, stream1);
            cudaMemcpyAsync(d_b1, host_b, n * n * sizeof(float), cudaMemcpyHostToDevice, stream1);
            tiled_matmul_rect<kTile><<<grid1, block, 0, stream1>>>(d_a1, d_b1, d_c1, m1, n, n);
            cudaMemcpyAsync(output + m0 * n, d_c1, m1 * n * sizeof(float), cudaMemcpyDeviceToHost, stream1);
            cudaStreamSynchronize(stream1);
        });

        t0.join();
        t1.join();
        const auto end_op = Clock::now();

        return {kernel_duration_ms, elapsed_ms(begin_op, end_op)};
    }

    void run_resident(float* output) {
        if (output == nullptr) throw std::invalid_argument("Multi-GPU output buffer is null");
        const dim3 block(kTile, kTile);

        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        tiled_matmul_rect<kTile><<<grid0, block, 0, stream0>>>(d_a0, d_b0, d_c0, m0, n, n);
        check_cuda(cudaMemcpyAsync(output, d_c0, m0 * n * sizeof(float), cudaMemcpyDeviceToHost, stream0),
                   "D2H C0 copy");

        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        tiled_matmul_rect<kTile><<<grid1, block, 0, stream1>>>(d_a1, d_b1, d_c1, m1, n, n);
        check_cuda(cudaMemcpyAsync(output + m0 * n, d_c1, m1 * n * sizeof(float), cudaMemcpyDeviceToHost, stream1),
                   "D2H C1 copy");

        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        check_cuda(cudaStreamSynchronize(stream0), "stream0 sync");
        check_cuda(cudaSetDevice(1), "cudaSetDevice(1)");
        check_cuda(cudaStreamSynchronize(stream1), "stream1 sync");
    }
};

MultiGpuRunner::MultiGpuRunner(std::size_t n, int tile, const float* a, const float* b)
    : impl_(std::make_unique<Impl>(n, tile, a, b)) {}
MultiGpuRunner::~MultiGpuRunner() = default;
MultiGpuRunner::MultiGpuRunner(MultiGpuRunner&&) noexcept = default;
MultiGpuRunner& MultiGpuRunner::operator=(MultiGpuRunner&&) noexcept = default;

MultiGpuTimings MultiGpuRunner::run(float* c) {
    if (!impl_) throw std::logic_error("Cannot run moved-from MultiGpuRunner");
    return impl_->run(c);
}

void MultiGpuRunner::run_resident(float* c) {
    if (!impl_) throw std::logic_error("Cannot run moved-from MultiGpuRunner");
    impl_->run_resident(c);
}

double MultiGpuRunner::setup_ms() const { return impl_->setup_duration_ms; }
std::string MultiGpuRunner::device_name() const { return impl_->name; }
int MultiGpuRunner::runtime_version() const { return impl_->runtime; }
int MultiGpuRunner::driver_version() const { return impl_->driver; }

int available_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

}  // namespace matmul

