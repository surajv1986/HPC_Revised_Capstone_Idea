// Optional Linux/Cachegrind driver for the reference-machine cache model.
#include "cpu_locality.hpp"
#include <valgrind/cachegrind.h>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const auto variant = cpu_locality::parse_variant(argv[1]);
    const auto block = std::stoul(argv[2]);
    const auto inputs = matmul::make_inputs(256, 42, matmul::InputKind::Random);
    std::vector<float> output(inputs.a.size());
    CACHEGRIND_START_INSTRUMENTATION;
    cpu_locality::multiply(inputs, output, variant, cpu_locality::Mode::Serial, block, 1);
    CACHEGRIND_STOP_INSTRUMENTATION;
    const auto check = matmul::validate(output, matmul::reference_fp64(inputs), 1e-3, 1e-3);
    if (!check.passed) return 1;
    std::cout << matmul::input_hash(inputs) << '\n';
}
