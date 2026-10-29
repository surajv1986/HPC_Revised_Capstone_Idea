#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace matmul {

enum class GpuVariant { Basic, Tiled };
enum class GpuProfileScope { Kernel, Operation };

struct GpuTimings {
    double kernel_ms = 0.0;
    double operation_ms = 0.0;
};

// A and B must remain alive and unchanged for this runner's lifetime.
// Each run measures two separate executions of the selected kernel:
// 1. CUDA-event timing with inputs already resident in device memory.
// 2. Host-wall timing of H2D copies, a launch, D2H copy, and completion.
// Context creation, buffers, and event creation belong to setup_ms().
class GpuRunner {
public:
    GpuRunner(std::size_t n, int tile, const float* a, const float* b);
    ~GpuRunner();
    GpuRunner(GpuRunner&&) noexcept;
    GpuRunner& operator=(GpuRunner&&) noexcept;
    GpuRunner(const GpuRunner&) = delete;
    GpuRunner& operator=(const GpuRunner&) = delete;

    GpuTimings run(GpuVariant variant, float* c);
    // One resident-input launch, checked completion and output download, with
    // no timing events or profiler capture. Intended for profile-mode warmup.
    void run_resident(GpuVariant variant, float* c);
    // Capture exactly launches executions between cudaProfilerStart/Stop.
    // Kernel scope uses resident inputs and downloads after capture. Operation
    // scope includes H2D + launch + D2H + completion for each execution.
    // Final validation belongs outside the range. No benchmark timings return.
    void profile(GpuVariant variant, int launches, float* c,
                 GpuProfileScope scope = GpuProfileScope::Kernel);
    double setup_ms() const;
    std::string device_name() const;
    int runtime_version() const;
    int driver_version() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace matmul
