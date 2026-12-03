#include "cpu_locality.hpp"

#include <algorithm>
#include <chrono>
#include <omp.h>
#include <stdexcept>

#ifdef __FAST_MATH__
#error "The locality experiment must be built without fast-math."
#endif
#ifdef _MSC_VER
#pragma fp_contract(off)
#endif

namespace cpu_locality {
namespace {
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void owned_rows(const matmul::Inputs& inputs, std::vector<float>& output,
                RowRange rows, Variant variant, std::size_t block) {
    const auto n = inputs.n;
    const float* a = inputs.a.data();
    const float* b = inputs.b.data();
    float* c = output.data();
    // Include the same initialization policy for every loop order. Repeats
    // cannot accidentally accumulate a preceding trial's output.
    std::fill(c + rows.begin * n, c + rows.end * n, 0.0f);
    if (variant == Variant::Ijk) {
        for (auto i = rows.begin; i < rows.end; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                float sum = 0;
                for (std::size_t k = 0; k < n; ++k)
                    sum += a[i * n + k] * b[k * n + j];
                c[i * n + j] = sum;
            }
    } else if (variant == Variant::Ikj) {
        for (auto i = rows.begin; i < rows.end; ++i)
            for (std::size_t k = 0; k < n; ++k) {
                const float value = a[i * n + k];
                for (std::size_t j = 0; j < n; ++j)
                    c[i * n + j] += value * b[k * n + j];
            }
    } else {
        // ii/kk/jj tiles, then i/k/j. Every output element still accumulates k
        // in ascending order. Clip tiles at both N and each owner's row limit.
        // Advance to the clipped limit to avoid overflow for a huge block.
        for (auto ii = rows.begin; ii < rows.end;) {
            const auto i_end = ii + std::min(block, rows.end - ii);
            for (std::size_t kk = 0; kk < n;) {
                const auto k_end = kk + std::min(block, n - kk);
                for (std::size_t jj = 0; jj < n;) {
                    const auto j_end = jj + std::min(block, n - jj);
                    for (auto i = ii; i < i_end; ++i)
                        for (auto k = kk; k < k_end; ++k) {
                            const float value = a[i * n + k];
                            for (auto j = jj; j < j_end; ++j)
                                c[i * n + j] += value * b[k * n + j];
                        }
                    jj = j_end;
                }
                kk = k_end;
            }
            ii = i_end;
        }
    }
}

ThreadWork execute_owner(const matmul::Inputs& inputs, std::vector<float>& output,
                         Variant variant, std::size_t block, int tid, int team) {
    const auto rows = row_range(inputs.n, tid, team);
    ThreadWork work;
    work.thread_id = tid;
    work.row_begin = rows.begin;
    work.row_end = rows.end;
    if (rows.begin != rows.end) {
        const auto begin = Clock::now();
        owned_rows(inputs, output, rows, variant, block);
        work.duration_ms = elapsed(begin, Clock::now());
    }
    return work;
}
} // namespace

Variant parse_variant(const std::string& value) {
    if (value == "ijk") return Variant::Ijk;
    if (value == "ikj") return Variant::Ikj;
    if (value == "blocked") return Variant::Blocked;
    throw std::invalid_argument("Unknown CPU locality variant: " + value);
}

Mode parse_mode(const std::string& value) {
    if (value == "serial") return Mode::Serial;
    if (value == "omp") return Mode::OpenMP;
    throw std::invalid_argument("Mode must be serial or omp");
}

const char* name(Variant variant) {
    switch (variant) {
    case Variant::Ijk: return "ijk";
    case Variant::Ikj: return "ikj";
    case Variant::Blocked: return "blocked";
    }
    throw std::invalid_argument("Invalid CPU locality variant");
}

const char* name(Mode mode) {
    switch (mode) {
    case Mode::Serial: return "serial";
    case Mode::OpenMP: return "omp";
    }
    throw std::invalid_argument("Invalid CPU locality mode");
}

RowRange row_range(std::size_t n, int thread, int team_size) {
    if (team_size < 1 || thread < 0 || thread >= team_size)
        throw std::invalid_argument("Invalid row owner/team size");
    const auto team = static_cast<std::size_t>(team_size);
    const auto id = static_cast<std::size_t>(thread);
    const auto quotient = n / team;
    const auto remainder = n % team;
    const auto begin = id * quotient + std::min(id, remainder);
    return {begin, begin + quotient + (id < remainder ? 1 : 0)};
}

Execution multiply(const matmul::Inputs& inputs, std::vector<float>& output,
                   Variant variant, Mode mode, std::size_t block, int threads) {
    const auto count = matmul::checked_elements(inputs.n);
    if (inputs.a.size() != count || inputs.b.size() != count || output.size() != count)
        throw std::invalid_argument("Matrix buffer length does not match N*N");
    if (block == 0) throw std::invalid_argument("Block size must be positive");
    if (threads < 1 || threads > 4096)
        throw std::invalid_argument("Thread count must be between 1 and 4096");
    if (mode == Mode::Serial && threads != 1)
        throw std::invalid_argument("Serial mode requires --threads 1");
    (void)name(variant);
    (void)name(mode);
    Execution result;
    result.per_thread.resize(static_cast<std::size_t>(threads));
    if (mode == Mode::Serial) {
        const auto begin = Clock::now();
        result.per_thread[0] = execute_owner(inputs, output, variant, block, 0, 1);
        result.compute_ms = elapsed(begin, Clock::now());
        result.threads_actual = 1;
    } else {
        // Fixed contiguous ownership is a control for this locality study.
        // No runtime schedule, tasking, or reduction changes row assignments.
        omp_set_dynamic(0);
        const auto begin = Clock::now();
#pragma omp parallel num_threads(threads) shared(result)
        {
            const int team = omp_get_num_threads();
            const int tid = omp_get_thread_num();
#pragma omp single
            result.threads_actual = team;
            // The single's implicit barrier gives owners a common ready point.
            // Store timing before the parallel region's implicit final barrier.
            result.per_thread[static_cast<std::size_t>(tid)] =
                execute_owner(inputs, output, variant, block, tid, team);
        }
        result.compute_ms = elapsed(begin, Clock::now());
        result.per_thread.resize(static_cast<std::size_t>(result.threads_actual));
    }
    return result;
}
} // namespace cpu_locality
