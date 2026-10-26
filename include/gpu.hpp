#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace matmul {

enum class GpuVariant { Basic, Tiled };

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
    double setup_ms() const;
    std::string device_name() const;
    int runtime_version() const;
    int driver_version() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace matmul
