#include "gpu_multi.hpp"
#include "gpu_execution.hpp"
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace matmul {
namespace {
constexpr unsigned kTile = 16;
using Clock = std::chrono::steady_clock;
#ifdef MATMUL_ENABLE_TEST_HOOKS
std::atomic<int> failure_countdown{-1}, live_resources{0};
std::atomic<bool> fail_operation{false};
#endif
void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
#ifdef MATMUL_ENABLE_TEST_HOOKS
    if (failure_countdown.load() >= 0 && failure_countdown.fetch_sub(1) == 0)
        throw std::runtime_error(std::string("Injected CUDA failure: ") + operation);
#endif
}
void acquired(cudaError_t status, const char* operation) {
#ifdef MATMUL_ENABLE_TEST_HOOKS
    if (status == cudaSuccess) ++live_resources;
#endif
    check_cuda(status, operation);
}
void released() noexcept {
#ifdef MATMUL_ENABLE_TEST_HOOKS
    --live_resources;
#endif
}
std::string uuid_string(const cudaUUID_t& uuid) {
    std::ostringstream out;
    out << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out << '-';
        out << std::setw(2) << static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[i]));
    }
    return out.str();
}
template<unsigned Tile>
__global__ void tiled_matmul_rect(const float* a, const float* b, float* c,
                                  std::size_t rows, std::size_t n) {
    __shared__ float as[Tile][Tile], bs[Tile][Tile];
    const unsigned tx = threadIdx.x, ty = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * Tile + ty;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * Tile + tx;
    const std::size_t steps = n / Tile + (n % Tile != 0);
    float sum = 0.0f;
    for (std::size_t q = 0; q < steps; ++q) {
        const auto ak = q * Tile + tx, bk = q * Tile + ty;
        as[ty][tx] = row < rows && ak < n ? a[row * n + ak] : 0.0f;
        bs[ty][tx] = bk < n && col < n ? b[bk * n + col] : 0.0f;
        __syncthreads();
        for (unsigned k = 0; k < Tile; ++k) sum += as[ty][k] * bs[k][tx];
        __syncthreads();
    }
    if (row < rows && col < n) c[row * n + col] = sum;
}
struct DeviceState {
    GpuDeviceInfo info;
    float *a = nullptr, *b = nullptr, *c = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    dim3 grid;
    std::size_t n;
    DeviceState(int ordinal, std::size_t size, std::size_t first, std::size_t rows) : n(size) {
        info.ordinal = ordinal; info.row_start = first; info.row_count = rows; info.active = rows != 0;
    }
    ~DeviceState() noexcept {
        if (!a && !b && !c && !stream && !start && !stop) return;
        int previous = -1;
        cudaGetDevice(&previous); cudaSetDevice(info.ordinal);
        if (stream) cudaStreamSynchronize(stream);
        if (a) { cudaFree(a); released(); }
        if (b) { cudaFree(b); released(); }
        if (c) { cudaFree(c); released(); }
        if (start) { cudaEventDestroy(start); released(); }
        if (stop) { cudaEventDestroy(stop); released(); }
        if (stream) { cudaStreamDestroy(stream); released(); }
        if (previous >= 0) cudaSetDevice(previous);
    }
    void initialize(const float* host_a, const float* host_b) {
        check_cuda(cudaSetDevice(info.ordinal), "select setup device");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, info.ordinal), "device properties");
        info.name = properties.name; info.uuid = uuid_string(properties.uuid);
        info.compute_capability = std::to_string(properties.major) + "." + std::to_string(properties.minor);
        if (!info.active) return;
        const auto columns = n / kTile + (n % kTile != 0);
        const auto rows = info.row_count / kTile + (info.row_count % kTile != 0);
        if (columns > static_cast<std::size_t>(properties.maxGridSize[0]) ||
            rows > static_cast<std::size_t>(properties.maxGridSize[1]) ||
            columns > std::numeric_limits<unsigned>::max() || rows > std::numeric_limits<unsigned>::max() ||
            properties.maxThreadsPerBlock < static_cast<int>(kTile * kTile) ||
            properties.maxThreadsDim[0] < static_cast<int>(kTile) || properties.maxThreadsDim[1] < static_cast<int>(kTile) ||
            properties.sharedMemPerBlock < 2 * kTile * kTile * sizeof(float))
            throw std::invalid_argument("Selected device cannot execute this tiled partition");
        grid = dim3(static_cast<unsigned>(columns), static_cast<unsigned>(rows));
        acquired(cudaMalloc(reinterpret_cast<void**>(&a), info.row_count * n * sizeof(float)), "allocate partition A");
        acquired(cudaMalloc(reinterpret_cast<void**>(&b), n * n * sizeof(float)), "allocate full B");
        acquired(cudaMalloc(reinterpret_cast<void**>(&c), info.row_count * n * sizeof(float)), "allocate partition C");
        acquired(cudaStreamCreate(&stream), "create partition stream");
        acquired(cudaEventCreate(&start), "create start event");
        acquired(cudaEventCreate(&stop), "create stop event");
        upload(host_a, host_b);
        check_cuda(cudaStreamSynchronize(stream), "setup completion");
    }
    void upload(const float* host_a, const float* host_b) {
        check_cuda(cudaMemcpyAsync(a, host_a + info.row_start * n, info.row_count * n * sizeof(float),
                                  cudaMemcpyHostToDevice, stream), "partition A H2D");
        check_cuda(cudaMemcpyAsync(b, host_b, n * n * sizeof(float), cudaMemcpyHostToDevice, stream), "full B H2D");
    }
    void launch(bool operation = false) {
        tiled_matmul_rect<kTile><<<grid, dim3(kTile, kTile), 0, stream>>>(a, b, c, info.row_count, n);
        check_cuda(cudaGetLastError(), "partition kernel launch");
#ifdef MATMUL_ENABLE_TEST_HOOKS
        if (operation && fail_operation.exchange(false)) throw std::runtime_error("Injected operation failure");
#else
        (void)operation;
#endif
    }
    void download(float* output) {
        check_cuda(cudaMemcpyAsync(output + info.row_start * n, c, info.row_count * n * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream), "partition C D2H");
    }
};
}
struct MultiGpuRunner::Impl {
    std::size_t n;
    const float *host_a, *host_b;
    std::array<std::unique_ptr<DeviceState>, 2> partitions;
    std::vector<std::size_t> active;
    double setup_duration_ms = 0.0;
    int runtime = 0, driver = 0;
    Impl(std::size_t size, int tile, const float* a, const float* b)
        : n(size), host_a(a), host_b(b), active(detail::active_partitions(size)) {
        const auto begin = Clock::now();
        if (tile != static_cast<int>(kTile) || !a || !b)
            throw std::invalid_argument("Multi-GPU requires tile=16 and non-null inputs");
        const auto maximum = std::numeric_limits<std::size_t>::max();
        if (n > maximum / n || n * n > maximum / sizeof(float))
            throw std::invalid_argument("Multi-GPU dimensions overflow byte size");
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count), "device count");
        if (count < 2) throw std::runtime_error("cuda-multi requires two visible CUDA devices");
        check_cuda(cudaRuntimeGetVersion(&runtime), "runtime version");
        check_cuda(cudaDriverGetVersion(&driver), "driver version");
        const auto upper = n / 2;
        partitions[0] = std::make_unique<DeviceState>(0, n, 0, upper);
        partitions[1] = std::make_unique<DeviceState>(1, n, upper, n - upper);
        for (auto& partition : partitions) partition->initialize(host_a, host_b);
        setup_duration_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    template<class Work> double workers(Work work) {
        return detail::coordinated_workers(active.size(), [&](std::size_t i) {
            check_cuda(cudaSetDevice(partitions[active[i]]->info.ordinal), "select worker device");
        }, [&](std::size_t i) {
            auto& p = *partitions[active[i]];
            try { work(p); }
            catch (...) { cudaStreamSynchronize(p.stream); throw; }
        });
    }
    void synchronize() {
        for (auto index : active) {
            auto& p = *partitions[index];
            check_cuda(cudaSetDevice(p.info.ordinal), "select synchronization device");
            check_cuda(cudaStreamSynchronize(p.stream), "partition completion");
        }
    }
    MultiGpuTimings run(float* output, float* resident_output) {
        if (!output || (resident_output && resident_output == output))
            throw std::invalid_argument("Distinct operation/resident outputs are required");
        synchronize();
        MultiGpuTimings timings;
        timings.resident_makespan_ms = workers([&](DeviceState& p) {
            check_cuda(cudaEventRecord(p.start, p.stream), "resident start event");
            p.launch();
            check_cuda(cudaEventRecord(p.stop, p.stream), "resident stop event");
            check_cuda(cudaEventSynchronize(p.stop), "resident completion");
        });
        for (auto index : active) {
            auto& p = *partitions[index];
            check_cuda(cudaSetDevice(p.info.ordinal), "select event device");
            float milliseconds = 0;
            check_cuda(cudaEventElapsedTime(&milliseconds, p.start, p.stop), "partition event duration");
            timings.device_kernel_ms[index] = milliseconds;
            timings.kernel_ms = std::max(timings.kernel_ms, static_cast<double>(milliseconds));
            if (resident_output) p.download(resident_output);
        }
        synchronize();
        timings.operation_ms = workers([&](DeviceState& p) {
            p.upload(host_a, host_b); p.launch(true); p.download(output);
            check_cuda(cudaStreamSynchronize(p.stream), "operation completion");
        });
        return timings;
    }
    void resident(float* output) {
        if (!output) throw std::invalid_argument("Null resident output");
        workers([&](DeviceState& p) { p.launch(); p.download(output);
            check_cuda(cudaStreamSynchronize(p.stream), "resident warmup completion"); });
    }
    void profile(int operations, float* output, GpuProfileScope scope) {
        if (operations < 1 || !output || (scope != GpuProfileScope::Kernel && scope != GpuProfileScope::Operation))
            throw std::invalid_argument("Invalid multi-GPU profile request");
        synchronize();
        std::vector<std::size_t> started;
        try {
            for (auto index : active) {
                check_cuda(cudaSetDevice(partitions[index]->info.ordinal), "select profiler device");
                const auto status = cudaProfilerStart();
                if (status == cudaSuccess) started.push_back(index);
                check_cuda(status, "start device profiler");
            }
            for (int repeat = 0; repeat < operations; ++repeat) workers([&](DeviceState& p) {
                if (scope == GpuProfileScope::Operation) p.upload(host_a, host_b);
                p.launch(scope == GpuProfileScope::Operation);
                if (scope == GpuProfileScope::Operation) p.download(output);
                check_cuda(cudaStreamSynchronize(p.stream), "profile partition completion");
            });
        } catch (...) {
            for (auto index : started) { cudaSetDevice(partitions[index]->info.ordinal); cudaProfilerStop(); }
            throw;
        }
        std::exception_ptr stop_error;
        for (auto index : started) try {
            check_cuda(cudaSetDevice(partitions[index]->info.ordinal), "select profiler stop device");
            check_cuda(cudaProfilerStop(), "stop device profiler");
        } catch (...) { if (!stop_error) stop_error = std::current_exception(); }
        if (stop_error) std::rethrow_exception(stop_error);
        if (scope == GpuProfileScope::Kernel) {
            for (auto index : active) {
                check_cuda(cudaSetDevice(partitions[index]->info.ordinal), "select profile download device");
                partitions[index]->download(output);
            }
            synchronize();
        }
    }
};
MultiGpuRunner::MultiGpuRunner(std::size_t n, int tile, const float* a, const float* b)
    : impl_(std::make_unique<Impl>(n, tile, a, b)) {}
MultiGpuRunner::~MultiGpuRunner() = default;
MultiGpuRunner::MultiGpuRunner(MultiGpuRunner&&) noexcept = default;
MultiGpuRunner& MultiGpuRunner::operator=(MultiGpuRunner&&) noexcept = default;
MultiGpuTimings MultiGpuRunner::run(float* c, float* resident) {
    if (!impl_) throw std::logic_error("Moved-from multi-GPU runner");
    return impl_->run(c, resident);
}
void MultiGpuRunner::run_resident(float* c) { if (!impl_) throw std::logic_error("Moved-from runner"); impl_->resident(c); }
void MultiGpuRunner::profile(int n, float* c, GpuProfileScope scope) { if (!impl_) throw std::logic_error("Moved-from runner"); impl_->profile(n, c, scope); }
double MultiGpuRunner::setup_ms() const { return impl_->setup_duration_ms; }
std::vector<GpuDeviceInfo> MultiGpuRunner::devices() const {
    std::vector<GpuDeviceInfo> result;
    for (const auto& p : impl_->partitions) result.push_back(p->info);
    return result;
}
std::string MultiGpuRunner::device_name() const { return impl_->partitions[0]->info.name + " + " + impl_->partitions[1]->info.name; }
std::string MultiGpuRunner::device_set_id() const {
    std::string result;
    for (auto index : impl_->active) { if (!result.empty()) result += '+'; result += impl_->partitions[index]->info.uuid; }
    return result;
}
int MultiGpuRunner::active_device_count() const { return static_cast<int>(impl_->active.size()); }
int MultiGpuRunner::runtime_version() const { return impl_->runtime; }
int MultiGpuRunner::driver_version() const { return impl_->driver; }
int available_device_count() { int count = 0; check_cuda(cudaGetDeviceCount(&count), "device count"); return count; }
#ifdef MATMUL_ENABLE_TEST_HOOKS
namespace testing {
void fail_multi_gpu_after(int calls) { failure_countdown.store(calls); }
void fail_multi_gpu_operation_once() { fail_operation.store(true); }
int multi_gpu_live_resources() { return live_resources.load(); }
}
#endif
} // namespace matmul
