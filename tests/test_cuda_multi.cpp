#include "gpu_multi.hpp"
#include "matmul.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void fixture(const matmul::Inputs& input, bool exact) {
    const auto expected = matmul::reference_fp64(input);
    matmul::MultiGpuRunner runner(input.n, 16, input.a.data(), input.b.data());
    require(runner.active_device_count() == (input.n == 1 ? 1 : 2), "Wrong active device count");
    const auto devices = runner.devices();
    require(devices.size() == 2 && devices[0].row_count + devices[1].row_count == input.n, "Partition coverage");
    require(devices[1].row_start == input.n / 2 && !runner.device_set_id().empty(), "Partition identity");
    std::vector<float> operation(expected.size()), resident(expected.size());
    for (int repeat = 0; repeat < 2; ++repeat) {
        std::fill(operation.begin(), operation.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(resident.begin(), resident.end(), std::numeric_limits<float>::quiet_NaN());
        const auto timing = runner.run(operation.data(), resident.data());
        require(matmul::validate(operation, expected, exact ? 0 : 1e-3, exact ? 0 : 1e-3).passed, "Operation output failed");
        require(matmul::validate(resident, expected, exact ? 0 : 1e-3, exact ? 0 : 1e-3).passed, "Resident output failed");
        require(timing.resident_makespan_ms > 0 && timing.operation_ms > 0 && timing.kernel_ms > 0, "Missing timing");
        if (input.n == 1) require(timing.device_kernel_ms[0] == 0, "Empty device launched");
    }
    if (input.n == 1 || input.n == 17) {
        runner.run_resident(operation.data());
        for (auto scope : {matmul::GpuProfileScope::Kernel, matmul::GpuProfileScope::Operation}) {
            std::fill(operation.begin(), operation.end(), std::numeric_limits<float>::quiet_NaN());
            runner.profile(2, operation.data(), scope);
            require(matmul::validate(operation, expected, exact ? 0 : 1e-3, exact ? 0 : 1e-3).passed, "Profile output failed");
        }
    }
}
int main() {
    try {
        if (matmul::available_device_count() < 2) { std::cout << "SKIP: two CUDA devices required\n"; return 77; }
        fixture(matmul::make_inputs(2, 42, matmul::InputKind::Manual), true);
        for (std::size_t n : {1u, 2u, 17u, 31u, 32u, 33u, 257u}) {
            fixture(matmul::make_inputs(n, 42, matmul::InputKind::Random), false);
            for (auto kind : {matmul::InputKind::Identity, matmul::InputKind::Zero, matmul::InputKind::Ones})
                fixture(matmul::make_inputs(n, 42, kind), true);
        }
#ifdef MATMUL_ENABLE_TEST_HOOKS
        const auto input = matmul::make_inputs(17, 42, matmul::InputKind::Random);
        // Exercise every fallible construction stage, including partial owners.
        for (int call = 0; call < 25; ++call) {
            matmul::testing::fail_multi_gpu_after(call);
            bool caught = false;
            try { matmul::MultiGpuRunner runner(17, 16, input.a.data(), input.b.data()); }
            catch (const std::runtime_error&) { caught = true; }
            matmul::testing::fail_multi_gpu_after(-1);
            require(caught && matmul::testing::multi_gpu_live_resources() == 0, "Construction failure leaked ownership");
        }
        {
            matmul::MultiGpuRunner runner(17, 16, input.a.data(), input.b.data());
            std::vector<float> operation(17 * 17), resident(17 * 17);
            runner.run(operation.data(), resident.data());
            matmul::testing::fail_multi_gpu_operation_once();
            bool caught = false;
            try { runner.run(operation.data(), resident.data()); }
            catch (const std::runtime_error&) { caught = true; }
            require(caught, "Operation failure accepted stale numerical output");
            runner.run(operation.data(), resident.data());
            require(matmul::validate(operation, matmul::reference_fp64(input), 1e-3, 1e-3).passed, "Runner did not recover after checked failure");
        }
        require(matmul::testing::multi_gpu_live_resources() == 0, "Resource ownership leaked");
#endif
        std::cout << "Dual-device exact, random, uneven, profile and failure checks passed\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << "Multi-GPU failure: " << error.what() << '\n'; return 1; }
}
