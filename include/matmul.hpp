#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace matmul {

enum class InputKind { Random, Identity, Zero, Ones, Manual };

struct Inputs {
    std::size_t n;
    std::vector<float> a;
    std::vector<float> b;
};

struct Validation {
    bool passed = true;
    bool all_finite = true;
    std::size_t failed_elements = 0;
    double max_abs_error = 0;
    double relative_frobenius_error = 0;
};

std::size_t checked_elements(std::size_t n);
InputKind parse_input_kind(const std::string& name);
Inputs make_inputs(std::size_t n, std::uint32_t seed, InputKind kind);
std::string input_hash(const Inputs& inputs);
void multiply_serial(const Inputs& inputs, std::vector<float>& c);
int multiply_openmp(const Inputs& inputs, std::vector<float>& c, int threads);
std::vector<double> reference_fp64(const Inputs& inputs);
Validation validate(const std::vector<float>& actual, const std::vector<double>& reference,
                    double atol, double rtol);

} // namespace matmul
