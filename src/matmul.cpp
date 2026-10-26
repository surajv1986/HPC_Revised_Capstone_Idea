#include "matmul.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <omp.h>
#include <random>
#include <sstream>
#include <stdexcept>

#ifdef __FAST_MATH__
#error "The core benchmark must be built without fast-math."
#endif
#ifdef _MSC_VER
// Older MSVC versions can contract multiply/add even under /fp:precise.
#pragma fp_contract(off)
#endif

namespace matmul {
namespace {
void check_output(const Inputs& inputs, const std::vector<float>& c) {
    const auto count = checked_elements(inputs.n);
    if (inputs.a.size() != count || inputs.b.size() != count || c.size() != count)
        throw std::invalid_argument("Matrix buffer length does not match N*N");
}
} // namespace

std::size_t checked_elements(std::size_t n) {
    if (n == 0 || n > std::numeric_limits<std::size_t>::max() / n)
        throw std::invalid_argument("N must be positive and N*N must fit in size_t");
    const auto count = n * n;
    // Bound active host buffers (A, B, C and a full FP64 reference) to 1 GiB.
    // This is a conservative laptop guard, rather than an estimate of peak RSS.
    constexpr std::size_t bytes_per_element = 3 * sizeof(float) + sizeof(double);
    if (count > (std::size_t{1} << 30) / bytes_per_element)
        throw std::invalid_argument("N exceeds the 1 GiB matrix-buffer safety budget");
    return count;
}

InputKind parse_input_kind(const std::string& name) {
    if (name == "random") return InputKind::Random;
    if (name == "identity") return InputKind::Identity;
    if (name == "zero") return InputKind::Zero;
    if (name == "ones") return InputKind::Ones;
    if (name == "manual") return InputKind::Manual;
    throw std::invalid_argument("Unknown input: " + name);
}

Inputs make_inputs(std::size_t n, std::uint32_t seed, InputKind kind) {
    const auto count = checked_elements(n);
    if (kind == InputKind::Manual && n != 2)
        throw std::invalid_argument("The manual fixture requires --n 2");
    Inputs inputs{n, std::vector<float>(count), std::vector<float>(count)};
    std::mt19937 generator(seed);
    // The integer engine and this exact power-of-two conversion are portable.
    // std::uniform_real_distribution is deliberately avoided.
    auto bounded = [&generator]() {
        return static_cast<float>(generator() >> 8) * 0x1p-23f - 1.0f;
    };
    for (auto& value : inputs.a) value = bounded();
    for (auto& value : inputs.b) value = bounded();
    if (kind == InputKind::Identity || kind == InputKind::Zero) {
        std::fill(inputs.b.begin(), inputs.b.end(), 0.0f);
        if (kind == InputKind::Identity)
            for (std::size_t i = 0; i < n; ++i) inputs.b[i * n + i] = 1.0f;
    } else if (kind == InputKind::Ones) {
        std::fill(inputs.a.begin(), inputs.a.end(), 1.0f);
        std::fill(inputs.b.begin(), inputs.b.end(), 1.0f);
    } else if (kind == InputKind::Manual) {
        inputs.a = {1, 2, 3, 4};
        inputs.b = {5, 6, 7, 8};
    }
    return inputs;
}

std::string input_hash(const Inputs& inputs) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto byte = [&hash](unsigned char value) { hash ^= value; hash *= 1099511628211ULL; };
    const auto dimension = static_cast<std::uint64_t>(inputs.n);
    for (int i = 0; i < 8; ++i) byte(static_cast<unsigned char>(dimension >> (8 * i)));
    for (const auto* matrix : {&inputs.a, &inputs.b}) {
        for (float value : *matrix) {
            std::uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            for (int i = 0; i < 4; ++i) byte(static_cast<unsigned char>(bits >> (8 * i)));
        }
    }
    std::ostringstream out;
    out << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16) << hash;
    return out.str();
}

void multiply_serial(const Inputs& inputs, std::vector<float>& c) {
    check_output(inputs, c);
    const auto n = inputs.n;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < n; ++k)
                sum += inputs.a[i * n + k] * inputs.b[k * n + j];
            c[i * n + j] = sum;
        }
    }
}

int multiply_openmp(const Inputs& inputs, std::vector<float>& c, int threads) {
    check_output(inputs, c);
    if (threads < 1) throw std::invalid_argument("Thread count must be positive");
    int actual_threads = 0;
    const auto n = static_cast<std::ptrdiff_t>(inputs.n);
    omp_set_dynamic(0);
#pragma omp parallel num_threads(threads) shared(actual_threads)
    {
#pragma omp single
        actual_threads = omp_get_num_threads();
#pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            for (std::ptrdiff_t j = 0; j < n; ++j) {
                float sum = 0.0f;
                for (std::ptrdiff_t k = 0; k < n; ++k)
                    sum += inputs.a[i * n + k] * inputs.b[k * n + j];
                c[i * n + j] = sum;
            }
        }
    }
    return actual_threads;
}

std::vector<double> reference_fp64(const Inputs& inputs) {
    const auto n = inputs.n;
    std::vector<double> reference(checked_elements(n), 0.0);
    // Independent loop ordering, FP64 arithmetic and accumulation.
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < n; ++k) {
            const double a = inputs.a[i * n + k];
            for (std::size_t j = 0; j < n; ++j)
                reference[i * n + j] += a * static_cast<double>(inputs.b[k * n + j]);
        }
    return reference;
}

Validation validate(const std::vector<float>& actual, const std::vector<double>& reference,
                    double atol, double rtol) {
    if (actual.size() != reference.size()) throw std::invalid_argument("Reference length mismatch");
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0)
        throw std::invalid_argument("Tolerances must be finite and nonnegative");
    Validation result;
    long double error_squared = 0, reference_squared = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double expected = reference[i];
        const double value = actual[i];
        if (!std::isfinite(expected) || !std::isfinite(value)) {
            result.all_finite = false;
            ++result.failed_elements;
            continue;
        }
        const double difference = std::abs(value - expected);
        result.max_abs_error = std::max(result.max_abs_error, difference);
        error_squared += static_cast<long double>(difference) * difference;
        reference_squared += static_cast<long double>(expected) * expected;
        if (difference > atol + rtol * std::abs(expected)) ++result.failed_elements;
    }
    if (!result.all_finite) {
        result.max_abs_error = std::numeric_limits<double>::infinity();
        result.relative_frobenius_error = std::numeric_limits<double>::infinity();
    } else if (reference_squared == 0) {
        result.relative_frobenius_error = error_squared == 0 ? 0 : std::numeric_limits<double>::infinity();
    } else {
        result.relative_frobenius_error = static_cast<double>(std::sqrt(error_squared / reference_squared));
    }
    result.passed = result.all_finite && result.failed_elements == 0;
    return result;
}

} // namespace matmul
