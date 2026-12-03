#pragma once

#include "gpu.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace matmul {

using MultiGpuTimings = GpuTimings;

// Orchestrates tiled matrix multiplication collaboratively across 2 GPUs.
// Device 0 computes the upper half rows [0 .. M0-1];
// Device 1 computes the lower half rows [M0 .. N-1].
class MultiGpuRunner {
public:
    MultiGpuRunner(std::size_t n, int tile, const float* a, const float* b);
    ~MultiGpuRunner();
    MultiGpuRunner(MultiGpuRunner&&) noexcept;
    MultiGpuRunner& operator=(MultiGpuRunner&&) noexcept;
    MultiGpuRunner(const MultiGpuRunner&) = delete;
    MultiGpuRunner& operator=(const MultiGpuRunner&) = delete;

    MultiGpuTimings run(float* c, float* resident_output = nullptr);
    void run_resident(float* c);
    void profile(int operations, float* c, GpuProfileScope scope = GpuProfileScope::Kernel);
    double setup_ms() const;
    std::string device_name() const;
    int runtime_version() const;
    int driver_version() const;
    int active_device_count() const;
    std::vector<GpuDeviceInfo> devices() const;
    std::string device_set_id() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int available_device_count();

#ifdef MATMUL_ENABLE_TEST_HOOKS
namespace testing {
void fail_multi_gpu_after(int successful_calls);
void fail_multi_gpu_operation_once();
int multi_gpu_live_resources();
}
#endif

}  // namespace matmul

