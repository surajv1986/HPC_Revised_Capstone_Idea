#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace matmul {

struct MultiGpuTimings {
    double kernel_ms = 0.0;
    double operation_ms = 0.0;
};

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

    MultiGpuTimings run(float* c);
    void run_resident(float* c);
    double setup_ms() const;
    std::string device_name() const;
    int runtime_version() const;
    int driver_version() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int available_device_count();

}  // namespace matmul

