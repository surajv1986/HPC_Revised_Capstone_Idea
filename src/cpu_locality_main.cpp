#include "cpu_locality.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MATMUL_COMPILER_ID
#define MATMUL_COMPILER_ID "unknown"
#define MATMUL_COMPILER_VERSION "unknown"
#define MATMUL_BUILD_TYPE "unknown"
#define MATMUL_BUILD_FLAGS "unknown"
#endif

namespace {
namespace fs = std::filesystem;
struct Options {
    cpu_locality::Mode mode = cpu_locality::Mode::Serial;
    cpu_locality::Variant variant = cpu_locality::Variant::Ijk;
    std::size_t n = 256, block = 32;
    int threads = 1, warmup = 1, repeats = 5;
    std::uint32_t seed = 42;
    std::string input = "random";
    double atol = 1e-3, rtol = 1e-3;
    fs::path output;
};
struct CheckedCall {
    bool warmup;
    int trial;
    matmul::Validation validation;
};

template <typename T> T integer(const std::string& value, const std::string& option) {
    T parsed{};
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size())
        throw std::invalid_argument("Invalid integer for " + option + ": " + value);
    return parsed;
}

double tolerance(const std::string& value, const std::string& option) {
    std::size_t used = 0;
    const double number = std::stod(value, &used);
    if (used != value.size() || !std::isfinite(number) || number < 0)
        throw std::invalid_argument("Invalid nonnegative finite tolerance for " + option);
    return number;
}

void usage() {
    std::cout << "CPU locality study (separate from matmul_bench)\n"
        "cpu_locality_bench --mode serial|omp --variant ijk|ikj|blocked --n N\n"
        "  --block B --threads P --warmup W --repeats R --seed S\n"
        "  --input random|manual|identity|zero|ones --atol A --rtol R\n"
        "  --output-dir NEW_DIRECTORY\n"
        "Defaults: serial ijk, N=256, block=32, threads=1, warmup=1, repeats=5, seed=42.\n"
        "Serial requires one thread. Block is used only by blocked. All matrices\n"
        "use the same deterministic FP32 input policy as matmul_bench.\n";
}

Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (!seen.insert(key).second) throw std::invalid_argument("Repeated option: " + key);
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--mode") options.mode = cpu_locality::parse_mode(value);
        else if (key == "--variant") options.variant = cpu_locality::parse_variant(value);
        else if (key == "--n") options.n = integer<std::size_t>(value, key);
        else if (key == "--block") options.block = integer<std::size_t>(value, key);
        else if (key == "--threads") options.threads = integer<int>(value, key);
        else if (key == "--warmup") options.warmup = integer<int>(value, key);
        else if (key == "--repeats") options.repeats = integer<int>(value, key);
        else if (key == "--seed") options.seed = integer<std::uint32_t>(value, key);
        else if (key == "--input") options.input = value;
        else if (key == "--atol") options.atol = tolerance(value, key);
        else if (key == "--rtol") options.rtol = tolerance(value, key);
        else if (key == "--output-dir") options.output = value;
        else throw std::invalid_argument("Unknown option: " + key);
    }
    (void)matmul::checked_elements(options.n);
    (void)matmul::parse_input_kind(options.input);
    if (options.input == "manual" && options.n != 2)
        throw std::invalid_argument("The manual fixture requires --n 2");
    if (options.block == 0) throw std::invalid_argument("Block size must be positive");
    if (options.threads < 1 || options.threads > 4096)
        throw std::invalid_argument("Thread count must be between 1 and 4096");
    if (options.mode == cpu_locality::Mode::Serial && options.threads != 1)
        throw std::invalid_argument("Serial mode requires --threads 1");
    if (options.warmup < 0 || options.warmup > 100000 || options.repeats < 1 || options.repeats > 100000)
        throw std::invalid_argument("Warmup must be 0..100000; repeats must be 1..100000");
    if (options.output.empty()) throw std::invalid_argument("--output-dir NEW_DIRECTORY is required");
    return options;
}

std::string quoted(const std::string& value) {
    std::ostringstream stream;
    stream << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') stream << '\\' << c;
        else if (c < 0x20) stream << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
        else stream << c;
    }
    stream << '"';
    return stream.str();
}

std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

std::ofstream stream_for(const fs::path& path, bool binary = false) {
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path, std::ios::out | std::ios::trunc | (binary ? std::ios::binary : std::ios::openmode{}));
    stream << std::setprecision(17);
    return stream;
}

void save_matrix(const fs::path& path, const std::vector<float>& values) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "The artifact format requires IEEE754 binary32");
    auto stream = stream_for(path, true);
    // Specify a portable little-endian format, including on big-endian hosts.
    const std::uint32_t marker = 1;
    if (*reinterpret_cast<const unsigned char*>(&marker) == 1) {
        stream.write(reinterpret_cast<const char*>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(float)));
        stream.close();
        return;
    }
    for (float value : values) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const char bytes[4] = {static_cast<char>(bits), static_cast<char>(bits >> 8),
                               static_cast<char>(bits >> 16), static_cast<char>(bits >> 24)};
        stream.write(bytes, 4);
    }
    stream.close();
}

void write_validation(const fs::path& path, const std::vector<CheckedCall>& calls) {
    auto out = stream_for(path);
    const bool passed = !calls.empty() && std::all_of(calls.begin(), calls.end(),
        [](const auto& call) { return call.validation.passed; });
    out << "{\n  \"schema_version\": 1,\n  \"passed\": " << (passed ? "true" : "false")
        << ",\n  \"checked_calls\": " << calls.size() << ",\n  \"calls\": [";
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& call = calls[i];
        const auto& v = call.validation;
        if (i) out << ',';
        out << "\n    {\"phase\": " << quoted(call.warmup ? "warmup" : "measured")
            << ", \"trial\": " << call.trial << ", \"passed\": " << (v.passed ? "true" : "false")
            << ", \"all_finite\": " << (v.all_finite ? "true" : "false")
            << ", \"failed_elements\": " << v.failed_elements
            << ", \"max_abs_error\": " << json_number(v.max_abs_error)
            << ", \"relative_frobenius_error\": " << json_number(v.relative_frobenius_error) << '}';
    }
    out << "\n  ]\n}\n";
    out.close();
}

void write_metadata(const Options& o, const std::string& status, const std::string& hash,
                    int trial_count, const std::set<int>& observed, const std::string& error = "") {
    auto out = stream_for(o.output / "metadata.json");
    out << "{\n  \"schema_version\": 1,\n  \"study\": \"cpu_locality\",\n  \"status\": " << quoted(status)
        << ",\n  \"mode\": " << quoted(cpu_locality::name(o.mode))
        << ",\n  \"variant\": " << quoted(cpu_locality::name(o.variant))
        << ",\n  \"n\": " << o.n << ",\n  \"block\": " << o.block
        << ",\n  \"block_used\": " << (o.variant == cpu_locality::Variant::Blocked ? "true" : "false")
        << ",\n  \"threads_requested\": " << o.threads << ",\n  \"threads_observed\": [";
    bool first = true;
    for (int threads : observed) { if (!first) out << ','; first = false; out << threads; }
    out << "],\n  \"seed\": " << o.seed << ",\n  \"input\": " << quoted(o.input)
        << ",\n  \"input_hash\": " << quoted(hash) << ",\n  \"warmup\": " << o.warmup
        << ",\n  \"repeats\": " << o.repeats << ",\n  \"trial_count\": " << trial_count
        << ",\n  \"atol\": " << o.atol << ",\n  \"rtol\": " << o.rtol
        << ",\n  \"timer\": \"std::chrono::steady_clock\""
        << ",\n  \"timing_scope\": \"cpu_team_wall\""
        << ",\n  \"compute_scope\": \"Owned C row initialization and multiplication; OpenMP team entry, ready barrier and exit included. Input allocation/generation, FP64 reference, validation and file I/O excluded.\""
        << ",\n  \"per_thread_scope\": \"Elapsed useful work: own C row initialization and multiplication, before final team wait; includes OS preemption. Empty owners report zero. Not CPU utilization or summed team wall time.\""
        << ",\n  \"row_ownership\": \"Fixed contiguous balanced rows: quotient=N/team, first N%team owners get one extra row; independent of OMP_SCHEDULE.\""
        << ",\n  \"blocked_order\": \"ii,kk,jj,i,k,j; clip tiles at N and owner boundaries; ascending k accumulation\""
        << ",\n  \"output_format\": \"A.f32, B.f32, C.f32: N*N little-endian IEEE754 binary32, row-major; C is final checked output\""
        << ",\n  \"reference\": \"Existing matmul::reference_fp64, outside all timed calls; every warmup and measured output checked\""
        << ",\n  \"compiler_id\": " << quoted(MATMUL_COMPILER_ID)
        << ",\n  \"compiler_version\": " << quoted(MATMUL_COMPILER_VERSION)
        << ",\n  \"build_type\": " << quoted(MATMUL_BUILD_TYPE)
        << ",\n  \"build_flags\": " << quoted(MATMUL_BUILD_FLAGS);
    if (!error.empty()) out << ",\n  \"error\": " << quoted(error);
    out << "\n}\n";
    out.close();
}

int execute(Options options) {
    options.output = fs::absolute(options.output).lexically_normal();
    if (!fs::create_directories(options.output))
        throw std::invalid_argument("Refusing to reuse existing output directory: " + options.output.string());
    std::string hash;
    std::vector<CheckedCall> calls;
    int accepted = 0;
    std::set<int> observed;
    try {
        write_metadata(options, "running", hash, accepted, observed);
        const auto inputs = matmul::make_inputs(options.n, options.seed, matmul::parse_input_kind(options.input));
        hash = matmul::input_hash(inputs);
        save_matrix(options.output / "A.f32", inputs.a);
        save_matrix(options.output / "B.f32", inputs.b);
        const auto reference = matmul::reference_fp64(inputs);
        std::vector<float> output(reference.size());
        auto timings = stream_for(options.output / "timings.csv");
        auto workers = stream_for(options.output / "per_thread.csv");
        timings << "mode,variant,n,block,threads_requested,threads_actual,trial,compute_ms,input_hash,validation_passed,max_abs_error,relative_frobenius_error\n";
        workers << "trial,thread_id,duration_ms,row_begin,row_end,rows,threads_actual\n";
        write_metadata(options, "running", hash, accepted, observed);
        for (int call = 0; call < options.warmup + options.repeats; ++call) {
            const bool warmup = call < options.warmup;
            const int trial = warmup ? call + 1 : call - options.warmup + 1;
            std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
            const auto execution = cpu_locality::multiply(inputs, output, options.variant, options.mode,
                                                         options.block, options.threads);
            const auto validation = matmul::validate(output, reference, options.atol, options.rtol);
            calls.push_back({warmup, trial, validation});
            observed.insert(execution.threads_actual);
            if (!validation.passed) {
                save_matrix(options.output / "C.f32", output);
                write_validation(options.output / "validation.json", calls);
                write_metadata(options, "failed", hash, accepted, observed, "Numerical validation failed; rejected timing row");
                std::cerr << "Numerical validation failed; no timing row accepted for this call\n";
                return 3;
            }
            if (warmup) continue;
            timings << cpu_locality::name(options.mode) << ',' << cpu_locality::name(options.variant) << ','
                << options.n << ',' << options.block << ',' << options.threads << ',' << execution.threads_actual << ','
                << trial << ',' << execution.compute_ms << ',' << hash << ",true," << validation.max_abs_error
                << ',' << validation.relative_frobenius_error << '\n';
            for (const auto& work : execution.per_thread)
                workers << trial << ',' << work.thread_id << ',' << work.duration_ms << ',' << work.row_begin << ','
                    << work.row_end << ',' << work.row_end - work.row_begin << ',' << execution.threads_actual << '\n';
            timings.flush();
            workers.flush();
            ++accepted;
            write_metadata(options, "running", hash, accepted, observed);
            std::cout << "Accepted trial " << trial << '/' << options.repeats << ": " << execution.compute_ms
                      << " ms, observed threads=" << execution.threads_actual << '\n' << std::flush;
        }
        save_matrix(options.output / "C.f32", output);
        write_validation(options.output / "validation.json", calls);
        write_metadata(options, "complete", hash, accepted, observed);
        std::cout << "CPU locality results: " << options.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        // Preserve accepted rows and an honest incomplete/failed status.
        try {
            write_validation(options.output / "validation.json", calls);
            write_metadata(options, "failed", hash, accepted, observed, error.what());
        } catch (...) { /* Retain the original error if artifact writing also fails. */ }
        throw;
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << "cpu_locality_bench 1; " << MATMUL_COMPILER_ID << ' ' << MATMUL_COMPILER_VERSION << '\n';
            return 0;
        }
        return execute(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "CPU locality failed: " << error.what() << '\n';
        return 1;
    }
}
