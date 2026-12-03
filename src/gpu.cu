#include "gpu.hpp"

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <chrono>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <sstream>
#include <utility>

namespace matmul {
namespace {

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

struct DeviceBuffer {
    float* data = nullptr;
    ~DeviceBuffer() {
        // Destructors must also work while unwinding a failed CUDA operation.
        if (data != nullptr) cudaFree(data);
    }
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void allocate(std::size_t bytes) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data), bytes), "cudaMalloc");
    }
};

struct Event {
    cudaEvent_t value = nullptr;
    ~Event() {
        if (value != nullptr) cudaEventDestroy(value);
    }
    Event() = default;
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void create() { check_cuda(cudaEventCreate(&value), "cudaEventCreate"); }
};

__global__ void basic_matmul(const float* a, const float* b, float* c,
                             std::size_t n) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y +
                            threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                            threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (std::size_t k = 0; k < n; ++k) {
            sum += a[row * n + k] * b[k * n + col];
        }
        c[row * n + col] = sum;
    }
}

template <unsigned Tile>
__global__ void tiled_matmul(const float* a, const float* b, float* c,
                             std::size_t n) {
    __shared__ float as[Tile][Tile];
    __shared__ float bs[Tile][Tile];
    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * Tile + ty;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * Tile + tx;
    const std::size_t tile_count = n / Tile + (n % Tile != 0);
    float sum = 0.0f;

    // Even threads outside the last partial output tile visit every barrier.
    // Invalid loads write zero so partial input tiles have defined contents.
    for (std::size_t q = 0; q < tile_count; ++q) {
        const std::size_t a_col = q * Tile + tx;
        const std::size_t b_row = q * Tile + ty;
        as[ty][tx] = (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
        bs[ty][tx] = (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
        __syncthreads();

        for (unsigned k = 0; k < Tile; ++k) {
            sum += as[ty][k] * bs[k][tx];
        }
        // No thread may overwrite a shared tile until all readers finish.
        __syncthreads();
    }
    if (row < n && col < n) c[row * n + col] = sum;
}

void launch(GpuVariant variant, unsigned tile, dim3 grid, const float* a, const float* b,
            float* c, std::size_t n) {
    const dim3 block(tile, tile);
    switch (variant) {
        case GpuVariant::Basic:
            basic_matmul<<<grid, block>>>(a, b, c, n);
            break;
        case GpuVariant::Tiled:
            switch (tile) {
                case 8: tiled_matmul<8><<<grid, block>>>(a, b, c, n); break;
                case 16: tiled_matmul<16><<<grid, block>>>(a, b, c, n); break;
                case 32: tiled_matmul<32><<<grid, block>>>(a, b, c, n); break;
                default: throw std::invalid_argument("CUDA tiled size must be 8, 16 or 32");
            }
            break;
        default:
            throw std::invalid_argument("Unknown GPU variant");
    }
    check_cuda(cudaGetLastError(), "CUDA kernel launch");
}

template <unsigned Tile>
void check_tile_support(const cudaDeviceProp& properties) {
    constexpr unsigned threads = Tile * Tile;
    constexpr std::size_t shared_bytes = 2 * threads * sizeof(float);
    if (properties.maxThreadsPerBlock < static_cast<int>(threads) ||
        properties.maxThreadsDim[0] < static_cast<int>(Tile) ||
        properties.maxThreadsDim[1] < static_cast<int>(Tile) ||
        properties.sharedMemPerBlock < shared_bytes) {
        throw std::runtime_error("Unsupported CUDA tile " + std::to_string(Tile) + "x" +
                                 std::to_string(Tile) + ": device resource limits");
    }
    cudaFuncAttributes attributes{};
    check_cuda(cudaFuncGetAttributes(&attributes, tiled_matmul<Tile>), "CUDA tile kernel attributes");
    int active_blocks = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &active_blocks, tiled_matmul<Tile>, threads, 0), "CUDA tile resource feasibility");
    if (attributes.maxThreadsPerBlock < static_cast<int>(threads) || active_blocks < 1) {
        throw std::runtime_error("Unsupported CUDA tile " + std::to_string(Tile) + "x" +
                                 std::to_string(Tile) + ": device/kernel resource limits");
    }
}

}  // namespace

struct GpuRunner::Impl {
    std::size_t n;
    std::size_t bytes;
    unsigned tile;
    const float* host_a;
    const float* host_b;
    DeviceBuffer a;
    DeviceBuffer b;
    DeviceBuffer c;
    Event start;
    Event stop;
    dim3 grid;
    double setup_duration_ms = 0.0;
    std::string name;
    GpuDeviceInfo info;
    int runtime = 0;
    int driver = 0;

    Impl(std::size_t size, int tile_size, const float* input_a, const float* input_b)
        : n(size), bytes(0), tile(static_cast<unsigned>(tile_size)), host_a(input_a), host_b(input_b) {
        const auto begin = Clock::now();
        if (tile != 8 && tile != 16 && tile != 32) {
            throw std::invalid_argument("CUDA tiled size must be 8, 16 or 32; the frozen core uses 16");
        }
        if (n == 0 || input_a == nullptr || input_b == nullptr) {
            throw std::invalid_argument("CUDA inputs require n > 0 and non-null buffers");
        }
        const auto limit = std::numeric_limits<std::size_t>::max();
        if (n > limit / n || n * n > limit / sizeof(float)) {
            throw std::invalid_argument("CUDA matrix dimensions overflow the byte size");
        }
        bytes = n * n * sizeof(float);

        int count = 0;
        check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count == 0) throw std::runtime_error("No CUDA-capable device is available");
        check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
        name = properties.name;
        info.ordinal = 0; info.name = name; info.active = true; info.row_count = n;
        info.compute_capability = std::to_string(properties.major) + "." + std::to_string(properties.minor);
        std::ostringstream uuid;
        uuid << "GPU-" << std::hex << std::setfill('0');
        for (int i = 0; i < 16; ++i) {
            if (i == 4 || i == 6 || i == 8 || i == 10) uuid << '-';
            uuid << std::setw(2) << static_cast<unsigned>(static_cast<unsigned char>(properties.uuid.bytes[i]));
        }
        info.uuid = uuid.str();
        check_cuda(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
        check_cuda(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");

        const auto blocks = n / tile + (n % tile != 0);
        if (blocks > static_cast<std::size_t>(properties.maxGridSize[0]) ||
            blocks > static_cast<std::size_t>(properties.maxGridSize[1]) ||
            blocks > std::numeric_limits<unsigned>::max()) {
            throw std::invalid_argument("Matrix exceeds the CUDA device's 2D grid limits");
        }
        switch (tile) {
            case 8: check_tile_support<8>(properties); break;
            case 16: check_tile_support<16>(properties); break;
            case 32: check_tile_support<32>(properties); break;
        }
        grid = dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(blocks));
        a.allocate(bytes);
        b.allocate(bytes);
        c.allocate(bytes);
        start.create();
        stop.create();
        check_cuda(cudaMemcpy(a.data, host_a, bytes, cudaMemcpyHostToDevice),
                   "initial A host-to-device copy");
        check_cuda(cudaMemcpy(b.data, host_b, bytes, cudaMemcpyHostToDevice),
                   "initial B host-to-device copy");
        check_cuda(cudaDeviceSynchronize(), "CUDA setup completion");
        setup_duration_ms = elapsed_ms(begin, Clock::now());
    }

    GpuTimings run(GpuVariant variant, float* output, float* resident_output) {
        if (output == nullptr || (resident_output && output == resident_output))
            throw std::invalid_argument("CUDA operation/resident outputs must be distinct");
        check_cuda(cudaSetDevice(0), "select CUDA device");
        check_cuda(cudaDeviceSynchronize(), "pre-resident completion");

        // Scope 1: a single multiplication of resident inputs. Event creation,
        // initial uploads, output download, and validation are outside this.
        const auto resident_begin = Clock::now();
        check_cuda(cudaEventRecord(start.value), "cudaEventRecord(start)");
        launch(variant, tile, grid, a.data, b.data, c.data, n);
        check_cuda(cudaEventRecord(stop.value), "cudaEventRecord(stop)");
        check_cuda(cudaEventSynchronize(stop.value), "resident kernel completion");
        const double resident_makespan = elapsed_ms(resident_begin, Clock::now());
        float kernel_duration_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&kernel_duration_ms, start.value, stop.value),
                   "cudaEventElapsedTime");
        if (resident_output)
            check_cuda(cudaMemcpy(resident_output, c.data, bytes, cudaMemcpyDeviceToHost),
                       "resident output download outside timers");

        // Scope 2: a separate complete offload operation. Synchronous pageable
        // host copies deliberately model the project's ordinary vector inputs.
        // Complete any prior device work before this timer begins.
        check_cuda(cudaDeviceSynchronize(), "pre-operation synchronisation");
        const auto begin = Clock::now();
        check_cuda(cudaMemcpy(a.data, host_a, bytes, cudaMemcpyHostToDevice),
                   "A host-to-device copy");
        check_cuda(cudaMemcpy(b.data, host_b, bytes, cudaMemcpyHostToDevice),
                   "B host-to-device copy");
        launch(variant, tile, grid, a.data, b.data, c.data, n);
        check_cuda(cudaMemcpy(output, c.data, bytes, cudaMemcpyDeviceToHost),
                   "C device-to-host copy and kernel completion");
        check_cuda(cudaDeviceSynchronize(), "offload operation completion");
        const auto end = Clock::now();
        GpuTimings timings;
        timings.kernel_ms = kernel_duration_ms;
        timings.operation_ms = elapsed_ms(begin, end);
        timings.resident_makespan_ms = resident_makespan;
        timings.device_kernel_ms[0] = kernel_duration_ms;
        return timings;
    }

    void run_resident(GpuVariant variant, float* output) {
        if (output == nullptr) throw std::invalid_argument("CUDA output buffer is null");
        check_cuda(cudaSetDevice(0), "select resident CUDA device");
        launch(variant, tile, grid, a.data, b.data, c.data, n);
        check_cuda(cudaDeviceSynchronize(), "resident warmup completion");
        check_cuda(cudaMemcpy(output, c.data, bytes, cudaMemcpyDeviceToHost),
                   "resident warmup output download");
    }

    void profile(GpuVariant variant, int launches, float* output, GpuProfileScope scope) {
        if (output == nullptr) throw std::invalid_argument("CUDA output buffer is null");
        check_cuda(cudaSetDevice(0), "select profiler CUDA device");
        if (launches < 1) throw std::invalid_argument("Profile launch count must be positive");
        if (variant != GpuVariant::Basic && variant != GpuVariant::Tiled)
            throw std::invalid_argument("Unknown GPU variant");
        if (scope != GpuProfileScope::Kernel && scope != GpuProfileScope::Operation)
            throw std::invalid_argument("Unknown GPU profile scope");
        check_cuda(cudaDeviceSynchronize(), "pre-profile completion");
        check_cuda(cudaProfilerStart(), "cudaProfilerStart");
        try {
            for (int i = 0; i < launches; ++i) {
                if (scope == GpuProfileScope::Operation) {
                    check_cuda(cudaMemcpy(a.data, host_a, bytes, cudaMemcpyHostToDevice),
                               "profiled A host-to-device copy");
                    check_cuda(cudaMemcpy(b.data, host_b, bytes, cudaMemcpyHostToDevice),
                               "profiled B host-to-device copy");
                }
                launch(variant, tile, grid, a.data, b.data, c.data, n);
                if (scope == GpuProfileScope::Operation) {
                    check_cuda(cudaMemcpy(output, c.data, bytes, cudaMemcpyDeviceToHost),
                               "profiled C device-to-host copy");
                    check_cuda(cudaDeviceSynchronize(), "profiled offload operation completion");
                }
            }
            check_cuda(cudaDeviceSynchronize(), "profiled resident kernels completion");
        } catch (...) {
            // Close a started capture even when a launch/completion failed.
            // Preserve the original CUDA exception during cleanup.
            cudaProfilerStop();
            throw;
        }
        check_cuda(cudaProfilerStop(), "cudaProfilerStop");
        if (scope == GpuProfileScope::Kernel)
            check_cuda(cudaMemcpy(output, c.data, bytes, cudaMemcpyDeviceToHost),
                       "profile output download after capture");
    }
};

GpuRunner::GpuRunner(std::size_t n, int tile, const float* a, const float* b)
    : impl_(std::make_unique<Impl>(n, tile, a, b)) {}
GpuRunner::~GpuRunner() = default;
GpuRunner::GpuRunner(GpuRunner&&) noexcept = default;
GpuRunner& GpuRunner::operator=(GpuRunner&&) noexcept = default;

GpuTimings GpuRunner::run(GpuVariant variant, float* c, float* resident_output) {
    if (!impl_) throw std::logic_error("Cannot run a moved-from GpuRunner");
    return impl_->run(variant, c, resident_output);
}

void GpuRunner::run_resident(GpuVariant variant, float* c) {
    if (!impl_) throw std::logic_error("Cannot run a moved-from GpuRunner");
    impl_->run_resident(variant, c);
}

void GpuRunner::profile(GpuVariant variant, int launches, float* c, GpuProfileScope scope) {
    if (!impl_) throw std::logic_error("Cannot run a moved-from GpuRunner");
    impl_->profile(variant, launches, c, scope);
}
double GpuRunner::setup_ms() const { return impl_->setup_duration_ms; }
std::string GpuRunner::device_name() const { return impl_->name; }
int GpuRunner::runtime_version() const { return impl_->runtime; }
int GpuRunner::driver_version() const { return impl_->driver; }
std::vector<GpuDeviceInfo> GpuRunner::devices() const { return {impl_->info}; }
std::string GpuRunner::device_set_id() const { return impl_->info.uuid; }

}  // namespace matmul
