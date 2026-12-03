#include "cpu_locality.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template <class Function> void require_throws(Function function, const char* message) {
    try { function(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

void check_work(const cpu_locality::Execution& execution, std::size_t n, int requested) {
    require(execution.threads_actual >= 1 && execution.threads_actual <= requested,
            "Observed team differs from legal request");
    require(execution.per_thread.size() == static_cast<std::size_t>(execution.threads_actual),
            "Missing per-thread data");
    require(std::isfinite(execution.compute_ms) && execution.compute_ms >= 0, "Invalid team wall time");
    std::size_t next = 0;
    for (int id = 0; id < execution.threads_actual; ++id) {
        const auto& work = execution.per_thread[static_cast<std::size_t>(id)];
        const auto expected = cpu_locality::row_range(n, id, execution.threads_actual);
        require(work.thread_id == id && work.row_begin == expected.begin && work.row_end == expected.end,
                "Thread row ownership does not match the observed team");
        require(work.row_begin == next && work.row_end >= work.row_begin && work.row_end <= n,
                "Rows overlap, are omitted, or exceed N");
        next = work.row_end;
        require(std::isfinite(work.duration_ms) && work.duration_ms >= 0 &&
                work.duration_ms <= execution.compute_ms + 1e-6, "Invalid useful-work interval");
        if (work.row_begin == work.row_end)
            require(work.duration_ms == 0, "Empty partition reports useful work");
    }
    require(next == n, "Output rows not completely owned");
}

void check(const matmul::Inputs& inputs, bool exact) {
    const auto identity = matmul::input_hash(inputs);
    const auto reference = matmul::reference_fp64(inputs);
    std::vector<float> baseline(reference.size());
    matmul::multiply_serial(inputs, baseline);
    for (auto variant : {cpu_locality::Variant::Ijk, cpu_locality::Variant::Ikj, cpu_locality::Variant::Blocked})
        for (auto mode : {cpu_locality::Mode::Serial, cpu_locality::Mode::OpenMP})
            for (int requested : {1, 2, 4}) {
                if (mode == cpu_locality::Mode::Serial && requested != 1) continue;
                for (std::size_t block : {1u, 7u, 16u, 64u, 128u}) {
                    if (variant != cpu_locality::Variant::Blocked && block != 16) continue;
                    std::vector<float> output(reference.size(), std::numeric_limits<float>::quiet_NaN());
                    for (int repeat = 0; repeat < 2; ++repeat) {
                        const auto execution = cpu_locality::multiply(inputs, output, variant, mode, block, requested);
                        check_work(execution, inputs.n, requested);
                        const auto validation = matmul::validate(output, reference, exact ? 0 : 1e-3, exact ? 0 : 1e-3);
                        require(validation.passed, "Locality output does not match FP64");
                        require(output == baseline, "Loop order changed ascending-k FP32 arithmetic");
                    }
                }
            }
    require(matmul::input_hash(inputs) == identity, "A kernel modified shared input");
}
} // namespace

int main(int argc, char**) {
    try {
        if (argc > 1) {
            auto inputs = matmul::make_inputs(17, 42, matmul::InputKind::Random);
            std::vector<float> output(inputs.a.size());
            const auto execution = cpu_locality::multiply(inputs, output, cpu_locality::Variant::Blocked,
                                                         cpu_locality::Mode::OpenMP, 7, 4);
            check_work(execution, inputs.n, 4);
            require(execution.threads_actual <= 2, "OMP_THREAD_LIMIT was not reported accurately");
            require(matmul::validate(output, matmul::reference_fp64(inputs), 1e-3, 1e-3).passed,
                    "Reduced observed team corrupted output");
            return 0;
        }
        check(matmul::make_inputs(2, 42, matmul::InputKind::Manual), true);
        for (std::size_t n : {1u, 17u, 31u, 33u, 65u}) {
            check(matmul::make_inputs(n, 42, matmul::InputKind::Random), false);
            check(matmul::make_inputs(n, 42, matmul::InputKind::Identity), true);
            check(matmul::make_inputs(n, 42, matmul::InputKind::Zero), true);
            check(matmul::make_inputs(n, 42, matmul::InputKind::Ones), true);
        }
        auto inputs = matmul::make_inputs(2, 42, matmul::InputKind::Manual);
        std::vector<float> output(4);
        const auto run = [&](std::size_t block, int threads, cpu_locality::Mode mode) {
            return cpu_locality::multiply(inputs, output, cpu_locality::Variant::Blocked, mode, block, threads);
        };
        require_throws([&] { run(0, 1, cpu_locality::Mode::Serial); }, "Zero block accepted");
        require_throws([&] { run(7, 0, cpu_locality::Mode::OpenMP); }, "Zero threads accepted");
        require_throws([&] { run(7, 2, cpu_locality::Mode::Serial); }, "Multiple serial threads accepted");
        output.resize(3);
        require_throws([&] { run(7, 1, cpu_locality::Mode::Serial); }, "Short output accepted");
        require_throws([] { cpu_locality::row_range(17, 2, 2); }, "Invalid row owner accepted");
        require_throws([] { cpu_locality::parse_variant("transpose"); }, "Unknown variant accepted");
        require_throws([] { cpu_locality::parse_mode("gpu"); }, "Unknown mode accepted");
        std::cout << "CPU locality exact/random/ragged/repeat/ownership/timing and invalid-input checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
