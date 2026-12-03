#pragma once

#include "matmul.hpp"

#include <cstddef>
#include <string>
#include <vector>

// An optional CPU-only experiment. It does not change the frozen benchmark.
namespace cpu_locality {

enum class Variant { Ijk, Ikj, Blocked };
enum class Mode { Serial, OpenMP };

Variant parse_variant(const std::string& value);
Mode parse_mode(const std::string& value);
const char* name(Variant variant);
const char* name(Mode mode);

struct RowRange {
    std::size_t begin;
    std::size_t end;
};

// Explicit contiguous ownership, independent of the OpenMP runtime schedule.
RowRange row_range(std::size_t n, int thread, int team_size);

struct alignas(64) ThreadWork {
    int thread_id = 0;
    std::size_t row_begin = 0;
    std::size_t row_end = 0;
    double duration_ms = 0;
};

struct Execution {
    // Host steady-clock interval around the serial call or whole parallel team.
    double compute_ms = 0;
    int threads_actual = 0;
    std::vector<ThreadWork> per_thread;
};

// Each owner initializes its own C rows inside the measured region. Per-thread
// intervals end before the final team wait; team wall time includes fork/join.
Execution multiply(const matmul::Inputs& inputs, std::vector<float>& output,
                   Variant variant, Mode mode, std::size_t block, int threads);

} // namespace cpu_locality
