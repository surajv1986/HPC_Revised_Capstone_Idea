// Host-only test double for main.cpp's validation/output contract. This file
// never links into matmul_bench and never represents GPU verification evidence.
#include "gpu.hpp"
#include "gpu_multi.hpp"
#include "matmul.hpp"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace matmul {
namespace {
struct FakeData {
    Inputs inputs;
    explicit FakeData(std::size_t n, const float* a, const float* b)
        : inputs{n, std::vector<float>(a, a + n*n), std::vector<float>(b, b + n*n)} {}
    void output(float* c) {
        std::vector<float> result(inputs.n * inputs.n);
        multiply_serial(inputs, result);
        std::copy(result.begin(), result.end(), c);
    }
    GpuTimings run(float* c, float* resident, bool multi) {
        output(c);
        if (resident) output(resident);
        if (std::getenv("MATMUL_FAKE_WORKER_FAILURE")) throw std::runtime_error("Synthetic worker failure");
        if (resident && std::getenv("MATMUL_FAKE_CORRUPT_RESIDENT")) resident[0] = std::numeric_limits<float>::quiet_NaN();
        if (std::getenv("MATMUL_FAKE_CORRUPT_OPERATION")) c[0] = std::numeric_limits<float>::quiet_NaN();
        GpuTimings result;
        result.kernel_ms = 1; result.operation_ms = 3; result.resident_makespan_ms = 2;
        result.device_kernel_ms = {{1, multi ? 1.0 : 0.0}};
        if (multi && inputs.n == 1) result.device_kernel_ms[0] = 0;
        return result;
    }
};
GpuDeviceInfo info(int ordinal, std::size_t first, std::size_t rows) {
    GpuDeviceInfo d; d.ordinal = ordinal; d.row_start = first; d.row_count = rows;
    d.active = rows != 0; d.uuid = "TEST-ONLY-FAKE-" + std::to_string(ordinal);
    d.name = "Host test double (not a GPU)"; d.compute_capability = "test"; return d;
}
}
struct GpuRunner::Impl { FakeData data; Impl(std::size_t n, const float* a, const float* b) : data(n,a,b) {} };
GpuRunner::GpuRunner(std::size_t n, int, const float* a, const float* b) : impl_(std::make_unique<Impl>(n,a,b)) {}
GpuRunner::~GpuRunner() = default;
GpuRunner::GpuRunner(GpuRunner&&) noexcept = default;
GpuRunner& GpuRunner::operator=(GpuRunner&&) noexcept = default;
GpuTimings GpuRunner::run(GpuVariant, float* c, float* r) { return impl_->data.run(c,r,false); }
void GpuRunner::run_resident(GpuVariant, float* c) { impl_->data.output(c); }
void GpuRunner::profile(GpuVariant, int, float* c, GpuProfileScope) { impl_->data.output(c); }
double GpuRunner::setup_ms() const { return 0; }
std::string GpuRunner::device_name() const { return "Host test double"; }
int GpuRunner::runtime_version() const { return 0; }
int GpuRunner::driver_version() const { return 0; }
std::vector<GpuDeviceInfo> GpuRunner::devices() const { return {info(0,0,impl_->data.inputs.n)}; }
std::string GpuRunner::device_set_id() const { return "TEST-ONLY-FAKE-0"; }
struct MultiGpuRunner::Impl { FakeData data; Impl(std::size_t n, const float* a, const float* b) : data(n,a,b) {} };
MultiGpuRunner::MultiGpuRunner(std::size_t n, int, const float* a, const float* b) : impl_(std::make_unique<Impl>(n,a,b)) {}
MultiGpuRunner::~MultiGpuRunner() = default;
MultiGpuRunner::MultiGpuRunner(MultiGpuRunner&&) noexcept = default;
MultiGpuRunner& MultiGpuRunner::operator=(MultiGpuRunner&&) noexcept = default;
MultiGpuTimings MultiGpuRunner::run(float* c, float* r) { return impl_->data.run(c,r,true); }
void MultiGpuRunner::run_resident(float* c) { impl_->data.output(c); }
void MultiGpuRunner::profile(int, float* c, GpuProfileScope) { impl_->data.output(c); }
double MultiGpuRunner::setup_ms() const { return 0; }
std::string MultiGpuRunner::device_name() const { return "Host test doubles"; }
int MultiGpuRunner::runtime_version() const { return 0; }
int MultiGpuRunner::driver_version() const { return 0; }
int MultiGpuRunner::active_device_count() const { return impl_->data.inputs.n == 1 ? 1 : 2; }
std::vector<GpuDeviceInfo> MultiGpuRunner::devices() const {
    const auto n = impl_->data.inputs.n;
    return {info(0,0,n/2), info(1,n/2,n-n/2)};
}
std::string MultiGpuRunner::device_set_id() const { return active_device_count() == 1 ? "TEST-ONLY-FAKE-1" : "TEST-ONLY-FAKE-0+TEST-ONLY-FAKE-1"; }
int available_device_count() { return 2; }
}
