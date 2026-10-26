#include "matmul.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <class Function> void require_throws(Function function, const char* message) {
    try { function(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}
void check(const matmul::Inputs& inputs, bool exact) {
    const auto reference = matmul::reference_fp64(inputs);
    std::vector<float> serial(reference.size()), parallel(reference.size());
    matmul::multiply_serial(inputs, serial);
    const int actual_threads = matmul::multiply_openmp(inputs, parallel, 2);
    require(actual_threads >= 1 && actual_threads <= 2, "Invalid observed thread count");
    require(serial == parallel, "Serial/OpenMP arithmetic diverged");
    const auto result = matmul::validate(serial, reference, exact ? 0 : 1e-3, exact ? 0 : 1e-3);
    require(result.passed, "CPU numerical validation failed");
}
}

int main() {
    try {
        const auto manual = matmul::make_inputs(2, 42, matmul::InputKind::Manual);
        std::vector<float> output(4);
        matmul::multiply_serial(manual, output);
        require(output == std::vector<float>({19,22,43,50}), "Manual fixture failed");
        check(manual, true);
        for (std::size_t n : {1u,17u,31u,33u,257u}) {
            check(matmul::make_inputs(n, 42, matmul::InputKind::Random), false);
            for (auto kind : {matmul::InputKind::Identity, matmul::InputKind::Zero, matmul::InputKind::Ones})
                check(matmul::make_inputs(n, 42, kind), true);
        }
        const auto a = matmul::make_inputs(17, 42, matmul::InputKind::Random);
        const auto b = matmul::make_inputs(17, 42, matmul::InputKind::Random);
        const auto c = matmul::make_inputs(17, 43, matmul::InputKind::Random);
        require(a.a == b.a && a.b == b.b && matmul::input_hash(a) == matmul::input_hash(b), "Inputs are not reproducible");
        require(matmul::input_hash(a) != matmul::input_hash(c), "Different seeds share an unexpected hash");
        require(!matmul::validate({std::numeric_limits<float>::quiet_NaN()}, {0}, 1e-3, 1e-3).passed, "NaN accepted");
        require(!matmul::validate({std::numeric_limits<float>::infinity()}, {0}, 1e-3, 1e-3).passed, "Infinity accepted");
        require(!matmul::validate({1}, {0}, 0, 0).passed, "Wrong result accepted");
        require(matmul::validate({0}, {0}, 0, 0).relative_frobenius_error == 0, "Zero norm handling failed");
        require_throws([] { matmul::checked_elements(0); }, "Zero dimension accepted");
        require_throws([] { matmul::checked_elements(std::numeric_limits<std::size_t>::max()); }, "Dimension overflow accepted");
        require_throws([] { matmul::make_inputs(3, 0, matmul::InputKind::Manual); }, "Invalid manual fixture accepted");
        require_throws([&] { matmul::multiply_openmp(manual, output, 0); }, "Zero threads accepted");
        require_throws([] { matmul::validate({0}, {0}, -1, 0); }, "Negative tolerance accepted");
        std::cout << "CPU manual, structured, partial-tile, deterministic-input and error checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
