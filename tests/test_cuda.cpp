#include "gpu.hpp"
#include "matmul.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_fixture(const matmul::Inputs& inputs,
                   const std::vector<double>& expected,
                   double atol, double rtol,
                   const std::string& label) {
    matmul::GpuRunner runner(inputs.n, 16, inputs.a.data(), inputs.b.data());
    for (const auto variant : {matmul::GpuVariant::Basic, matmul::GpuVariant::Tiled}) {
        std::vector<float> c(inputs.a.size()), resident(inputs.a.size());
        // Check each invocation independently. Poison the host buffer again so
        // a missing download cannot pass by retaining a previous valid result.
        for (int invocation = 0; invocation < 2; ++invocation) {
            std::fill(c.begin(), c.end(), std::numeric_limits<float>::quiet_NaN());
            std::fill(resident.begin(), resident.end(), std::numeric_limits<float>::quiet_NaN());
            runner.run(variant, c.data(), resident.data());
            const auto check = matmul::validate(c, expected, atol, rtol);
            const auto resident_check = matmul::validate(resident, expected, atol, rtol);
            if (!check.passed || !resident_check.passed) {
                const auto name = variant == matmul::GpuVariant::Basic ? "basic" : "tiled";
                throw std::runtime_error(label + " / " + name +
                                         " / invocation " + std::to_string(invocation + 1) +
                                         ": failed full-matrix comparison");
            }
        }
    }
}

void check_profile_api() {
    const auto inputs = matmul::make_inputs(17, 42, matmul::InputKind::Random);
    const auto expected = matmul::reference_fp64(inputs);
    matmul::GpuRunner runner(inputs.n, 16, inputs.a.data(), inputs.b.data());
    std::vector<float> c(inputs.a.size());
    for (auto variant : {matmul::GpuVariant::Basic, matmul::GpuVariant::Tiled}) {
        std::fill(c.begin(), c.end(), std::numeric_limits<float>::quiet_NaN());
        runner.run_resident(variant, c.data());
        if (!matmul::validate(c, expected, 1e-3, 1e-3).passed)
            throw std::runtime_error("Resident profile warmup output is incorrect");
        for (auto scope : {matmul::GpuProfileScope::Kernel, matmul::GpuProfileScope::Operation}) {
            std::fill(c.begin(), c.end(), std::numeric_limits<float>::quiet_NaN());
            runner.profile(variant, 2, c.data(), scope);
            if (!matmul::validate(c, expected, 1e-3, 1e-3).passed)
                throw std::runtime_error("Captured profile output is incorrect");
        }
    }
    bool rejected = false;
    try { runner.profile(matmul::GpuVariant::Basic, 0, c.data()); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("Profile API accepted zero launches");
}

void check_optional_tiles() {
    for (const int tile : {8, 32}) {
        bool supported = true;
        for (const std::size_t n : {1u, 17u, 33u, 257u}) {
            const auto inputs = matmul::make_inputs(n, 42, matmul::InputKind::Random);
            const auto expected = matmul::reference_fp64(inputs);
            try {
                matmul::GpuRunner runner(n, tile, inputs.a.data(), inputs.b.data());
                std::vector<float> output(n * n), resident(n * n);
                runner.run(matmul::GpuVariant::Tiled, output.data(), resident.data());
                if (!matmul::validate(output, expected, 1e-3, 1e-3).passed ||
                    !matmul::validate(resident, expected, 1e-3, 1e-3).passed)
                    throw std::runtime_error("Optional tile output failed full FP64 comparison");
                for (const auto scope : {matmul::GpuProfileScope::Kernel, matmul::GpuProfileScope::Operation}) {
                    runner.profile(matmul::GpuVariant::Tiled, 1, output.data(), scope);
                    if (!matmul::validate(output, expected, 1e-3, 1e-3).passed)
                        throw std::runtime_error("Optional tile profile output failed FP64 comparison");
                }
            } catch (const std::runtime_error& error) {
                if (std::string(error.what()).rfind("Unsupported CUDA tile ", 0) != 0) throw;
                std::cout << "SKIP tile=" << tile << ": " << error.what() << '\n';
                supported = false;
                break;
            }
        }
        if (supported) std::cout << "Validated optional CUDA tile=" << tile << " including partial tiles.\n";
    }
    const matmul::Inputs manual{2, {1, 2, 3, 4}, {5, 6, 7, 8}};
    bool rejected = false;
    try { matmul::GpuRunner invalid(2, 7, manual.a.data(), manual.b.data()); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("Unsupported tile size was accepted");
}

}  // namespace

int main() {
    try {
        // The documented hand calculation is independent of the reference code.
        const matmul::Inputs manual{2, {1, 2, 3, 4}, {5, 6, 7, 8}};
        check_fixture(manual, {19, 22, 43, 50}, 0, 0, "manual 2x2");

        for (const std::size_t n : {1u, 17u, 31u, 33u, 257u}) {
            const auto random = matmul::make_inputs(n, 42, matmul::InputKind::Random);
            check_fixture(random, matmul::reference_fp64(random), 1e-3, 1e-3,
                          "seeded mixed-sign random n=" + std::to_string(n));

            // Build expected structured results directly rather than invoking
            // another matrix multiplication implementation as the oracle.
            auto identity = random;
            identity.b.assign(n * n, 0.0f);
            for (std::size_t i = 0; i < n; ++i) identity.b[i * n + i] = 1.0f;
            check_fixture(identity, std::vector<double>(random.a.begin(), random.a.end()),
                          0, 0, "A times I n=" + std::to_string(n));

            auto zero = random;
            zero.b.assign(n * n, 0.0f);
            check_fixture(zero, std::vector<double>(n * n, 0.0),
                          0, 0, "A times zero n=" + std::to_string(n));

            matmul::Inputs ones{n, std::vector<float>(n * n, 1.0f),
                               std::vector<float>(n * n, 1.0f)};
            check_fixture(ones, std::vector<double>(n * n, static_cast<double>(n)),
                          0, 0, "ones n=" + std::to_string(n));
        }
        check_profile_api();
        check_optional_tiles();
        std::cout << "CUDA basic and tiled checks passed: manual, random, identity, "
                     "zero, ones, and partial tiles through n=257.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CUDA correctness failure: " << error.what() << '\n';
        return 1;
    }
}
