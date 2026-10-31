#include "matmul.hpp"
#ifdef MATMUL_HAS_CUDA
#include "gpu.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __FAST_MATH__
#error "The core benchmark must be built without fast-math."
#endif
#ifndef MATMUL_VERSION
#define MATMUL_VERSION "0.1.0"
#endif
#ifndef MATMUL_COMPILER_ID
#define MATMUL_COMPILER_ID "unrecorded-direct-build"
#endif
#ifndef MATMUL_COMPILER_VERSION
#define MATMUL_COMPILER_VERSION __VERSION__
#endif
#ifndef MATMUL_BUILD_TYPE
#define MATMUL_BUILD_TYPE "unrecorded-direct-build"
#endif
#ifndef MATMUL_BUILD_FLAGS
#define MATMUL_BUILD_FLAGS "unrecorded-direct-build"
#endif
#ifndef MATMUL_CUDA_COMPILER_ID
#define MATMUL_CUDA_COMPILER_ID "unrecorded"
#endif
#ifndef MATMUL_CUDA_COMPILER_VERSION
#define MATMUL_CUDA_COMPILER_VERSION "unrecorded"
#endif
#ifndef MATMUL_CUDA_ARCHITECTURES
#define MATMUL_CUDA_ARCHITECTURES "unrecorded"
#endif
#ifndef MATMUL_CUDA_BUILD_FLAGS
#define MATMUL_CUDA_BUILD_FLAGS "unrecorded"
#endif

namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE-754 FP32 storage is required");
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "IEEE-754 FP64 storage is required");
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
struct Options {
    std::string variant = "serial";
    std::size_t n = 256;
    int threads = 1, tile = 16, warmup = 1, repeats = 5;
    std::uint32_t seed = 42;
    std::string input = "random";
    std::string profile_scope = "kernel";
    double atol = 1e-3, rtol = 1e-3;
    fs::path output_dir = "results/manual";
    fs::path reference;
    fs::path a_file, b_file;
    bool save_inputs = false, prepare_only = false, profile_only = false;
};
struct Trial {
    double cpu_ms = 0, kernel_ms = 0, operation_ms = 0;
    int threads_actual = 1;
    matmul::Validation validation;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::string quote(const std::string& text) {
    std::ostringstream result;
    result << '"';
    for (unsigned char value : text) {
        switch (value) {
        case '"': result << "\\\""; break;
        case '\\': result << "\\\\"; break;
        case '\n': result << "\\n"; break;
        case '\r': result << "\\r"; break;
        case '\t': result << "\\t"; break;
        default:
            if (value < 32) result << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(value) << std::dec;
            else result << static_cast<char>(value);
        }
    }
    result << '"';
    return result.str();
}
std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}
const char* boolean(bool value) { return value ? "true" : "false"; }
std::string environment(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}
std::ofstream output_file(const fs::path& path, bool binary = false) {
    std::ofstream out(path, std::ios::out | std::ios::trunc | (binary ? std::ios::binary : std::ios::openmode(0)));
    out.exceptions(std::ios::badbit | std::ios::failbit);
    return out;
}
bool host_is_little_endian() {
    const std::uint16_t marker = 1;
    return *reinterpret_cast<const unsigned char*>(&marker) == 1;
}
template <class T> void write_binary(const fs::path& path, const std::vector<T>& data) {
    auto out = output_file(path, true);
    if (host_is_little_endian()) {
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(T)));
    } else {
        for (const auto value : data) {
            unsigned char bytes[sizeof(T)];
            std::memcpy(bytes, &value, sizeof(T));
            std::reverse(bytes, bytes + sizeof(T));
            out.write(reinterpret_cast<const char*>(bytes), sizeof(T));
        }
    }
}
std::vector<double> read_reference(const fs::path& path, std::size_t elements) {
    if (fs::file_size(path) != elements * sizeof(double))
        throw std::invalid_argument("FP64 reference size must be exactly N*N*8 bytes");
    std::vector<double> values(elements);
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(elements * sizeof(double)));
    if (!host_is_little_endian()) {
        for (auto& value : values) {
            auto* bytes = reinterpret_cast<unsigned char*>(&value);
            std::reverse(bytes, bytes + sizeof(double));
        }
    }
    for (double value : values)
        if (!std::isfinite(value)) throw std::invalid_argument("FP64 reference contains a non-finite value");
    return values;
}
std::vector<float> read_input(const fs::path& path, std::size_t elements, const char* name) {
    if (fs::file_size(path) != elements * sizeof(float))
        throw std::invalid_argument(std::string(name) + " input size must be exactly N*N*4 bytes: " + path.u8string());
    std::vector<float> values(elements);
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(elements * sizeof(float)));
    if (!host_is_little_endian()) {
        for (auto& value : values) {
            auto* bytes = reinterpret_cast<unsigned char*>(&value);
            std::reverse(bytes, bytes + sizeof(float));
        }
    }
    for (float value : values)
        if (!std::isfinite(value)) throw std::invalid_argument(std::string(name) + " input contains a non-finite value");
    return values;
}
matmul::Inputs load_inputs(const Options& options) {
    if (options.input != "file")
        return matmul::make_inputs(options.n, options.seed, matmul::parse_input_kind(options.input));
    const auto count = matmul::checked_elements(options.n);
    return matmul::Inputs{options.n, read_input(options.a_file, count, "A"), read_input(options.b_file, count, "B")};
}
std::string reference_hash(const std::vector<double>& reference) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (double value : reference) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int i = 0; i < 8; ++i) { hash ^= static_cast<unsigned char>(bits >> (8 * i)); hash *= 1099511628211ULL; }
    }
    std::ostringstream out;
    out << "fnv1a64:" << std::hex << std::setfill('0') << std::setw(16) << hash;
    return out.str();
}
std::uint64_t integer(const std::string& text, const std::string& flag, std::uint64_t maximum) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument(flag + " requires an unsigned decimal integer");
    std::size_t consumed = 0;
    const auto value = std::stoull(text, &consumed);
    if (consumed != text.size() || value > maximum) throw std::invalid_argument(flag + " is out of range");
    return value;
}
double tolerance(const std::string& text, const std::string& flag) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value) || value < 0)
        throw std::invalid_argument(flag + " requires a finite nonnegative number");
    return value;
}
void help() {
    std::cout << "matmul_bench " MATMUL_VERSION "\n"
      "FP32 square matrix multiplication with complete FP64 validation.\n\n"
      "  --variant serial|omp|cuda-basic|cuda-tiled   default serial\n"
      "  --n N             positive square dimension, default 256\n"
      "  --threads P       OpenMP requested threads, default 1\n"
      "  --tile 16         fixed core CUDA block/tile size\n"
      "  --seed S          uint32 seed, default 42\n"
      "  --input random|identity|zero|ones|manual|file    default random\n"
      "  --a FILE --b FILE little-endian FP32 N*N row-major inputs for --input file\n"
      "  --warmup W        untimed calls outside capture, default 1\n"
      "  --repeats R       measured trials or captured kernel launches, default 5\n"
      "  --atol X --rtol X numerical tolerance, defaults 0.001 each\n"
      "  --reference FILE  little-endian FP64 N*N reference (otherwise computed)\n"
      "  --output-dir DIR  result directory, default results/manual\n"
      "  --save-inputs     write A.f32 and B.f32 as well as C.f32\n"
      "  --prepare-only    write inputs and metadata without multiplication\n"
      "  --profile-only    CUDA profiler capture with no benchmark rows\n"
      "  --profile-scope kernel|operation  capture scope, default kernel\n"
      "  --help --version\n\n"
      "Artifacts: timings.csv, validation.json, metadata.json, matrix.json, C.f32.\n"
      "Exit codes: 0 success; 2 argument/runtime error; 3 numerical failure.\n"
      "Existing artifacts with these names are overwritten. CUDA requires an enabled build.\n";
}
Options parse(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (!seen.insert(flag).second) throw std::invalid_argument("Duplicate option: " + flag);
        if (flag == "--save-inputs") { options.save_inputs = true; continue; }
        if (flag == "--prepare-only") { options.prepare_only = true; continue; }
        if (flag == "--profile-only") { options.profile_only = true; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++i];
        if (flag == "--variant") options.variant = value;
        else if (flag == "--n") options.n = static_cast<std::size_t>(integer(value, flag, std::numeric_limits<std::size_t>::max()));
        else if (flag == "--threads") options.threads = static_cast<int>(integer(value, flag, 1024));
        else if (flag == "--tile") options.tile = static_cast<int>(integer(value, flag, 1024));
        else if (flag == "--seed") options.seed = static_cast<std::uint32_t>(integer(value, flag, std::numeric_limits<std::uint32_t>::max()));
        else if (flag == "--warmup") options.warmup = static_cast<int>(integer(value, flag, 1000));
        else if (flag == "--repeats") options.repeats = static_cast<int>(integer(value, flag, 1000));
        else if (flag == "--input") options.input = value;
        else if (flag == "--profile-scope") options.profile_scope = value;
        else if (flag == "--atol") options.atol = tolerance(value, flag);
        else if (flag == "--rtol") options.rtol = tolerance(value, flag);
        else if (flag == "--output-dir") options.output_dir = fs::u8path(value);
        else if (flag == "--reference") options.reference = fs::u8path(value);
        else if (flag == "--a") options.a_file = fs::u8path(value);
        else if (flag == "--b") options.b_file = fs::u8path(value);
        else throw std::invalid_argument("Unknown option: " + flag);
    }
    matmul::checked_elements(options.n);
    if (options.input == "file") {
        if (options.a_file.empty() || options.b_file.empty())
            throw std::invalid_argument("--input file requires --a FILE and --b FILE");
    } else {
        matmul::parse_input_kind(options.input);
        if (!options.a_file.empty() || !options.b_file.empty())
            throw std::invalid_argument("--a and --b require --input file");
    }
    if (options.variant != "serial" && options.variant != "omp" && options.variant != "cuda-basic" && options.variant != "cuda-tiled")
        throw std::invalid_argument("Unknown variant: " + options.variant);
    if (options.threads < 1 || options.repeats < 1) throw std::invalid_argument("Threads and repeats must be positive");
    if (options.tile != 16) throw std::invalid_argument("The frozen core profile supports --tile 16 only");
    if (options.prepare_only && !options.reference.empty()) throw std::invalid_argument("--reference does not apply to --prepare-only");
    if (options.prepare_only && options.profile_only)
        throw std::invalid_argument("--profile-only cannot be combined with --prepare-only");
    if (options.profile_only && options.variant.rfind("cuda-", 0) != 0)
        throw std::invalid_argument("--profile-only requires cuda-basic or cuda-tiled");
    if (seen.count("--profile-scope") && !options.profile_only)
        throw std::invalid_argument("--profile-scope requires --profile-only");
    if (options.profile_scope != "kernel" && options.profile_scope != "operation")
        throw std::invalid_argument("--profile-scope must be kernel or operation");
    if (!options.prepare_only && options.variant != "omp" && options.threads != 1)
        throw std::invalid_argument("--threads only applies to the omp variant; use 1 for other variants");
#ifndef MATMUL_HAS_CUDA
    if (!options.prepare_only && options.variant.rfind("cuda-", 0) == 0)
        throw std::invalid_argument("This build has no CUDA support. Configure -DMATMUL_ENABLE_CUDA=ON with nvcc, or use serial/omp.");
#endif
    return options;
}
void write_manifest(const Options& options, const std::string& hash, bool computed) {
    auto out = output_file(options.output_dir / "matrix.json");
    out << "{\n  \"schema_version\": 1,\n  \"shape\": [" << options.n << ',' << options.n
        << "],\n  \"dtype\": \"float32\",\n  \"order\": \"C\",\n  \"byte_order\": \"little\",\n  \"seed\": " << options.seed
        << ",\n  \"input\": " << quote(options.input) << ",\n  \"input_hash\": " << quote(hash) << ",\n  \"files\": {";
    if (options.save_inputs || options.prepare_only) out << "\"A\": \"A.f32\", \"B\": \"B.f32\"";
    if (computed) {
        if (options.save_inputs) out << ", ";
        out << "\"C\": \"C.f32\"";
    }
    out << "}\n}\n";
}
void invalidate_previous_results(const Options& options) {
    const char* names[] = {"timings.csv", "validation.json", "metadata.json", "matrix.json", "A.f32", "B.f32", "C.f32"};
    // Command logs and cached references have separate filenames and stay intact.
    // Reject a reference that conflicts with a result before removing anything.
    for (const char* name : names) {
        const auto path = options.output_dir / name;
        if (!options.reference.empty() && fs::exists(options.reference) && fs::exists(path) && fs::equivalent(options.reference, path))
            throw std::invalid_argument("The reference path conflicts with an output artifact: " + path.u8string());
        for (const auto& input : {options.a_file, options.b_file})
            if (!input.empty() && fs::exists(input) && fs::exists(path) && fs::equivalent(input, path))
                throw std::invalid_argument("An --a/--b input conflicts with an output artifact; read inputs from another directory: " + path.u8string());
    }
    for (const char* name : names) fs::remove(options.output_dir / name);
}
void write_validation(const Options& options, const matmul::Validation& result, const std::string& source, int checked) {
    auto out = output_file(options.output_dir / "validation.json");
    out << "{\n  \"schema_version\": 1,\n  \"passed\": " << boolean(result.passed)
        << ",\n  \"all_finite\": " << boolean(result.all_finite)
        << ",\n  \"failed_elements_across_calls\": " << result.failed_elements
        << ",\n  \"max_abs_error\": " << json_number(result.max_abs_error)
        << ",\n  \"relative_frobenius_error\": " << json_number(result.relative_frobenius_error)
        << ",\n  \"atol\": " << json_number(options.atol) << ",\n  \"rtol\": " << json_number(options.rtol)
        << ",\n  \"reference_dtype\": \"float64\",\n  \"reference_source\": " << quote(source)
        << ",\n  \"checked_calls\": " << checked << ",\n  \"comparison\": \"abs(actual-reference) <= atol + rtol*abs(reference)\"\n}\n";
}
void write_metadata(const Options& options, const std::string& hash, double setup_ms, double reference_ms,
                    const std::string& source, const std::string& ref_hash, int actual,
                    const std::string& device = "", int runtime = 0, int driver = 0,
                    int captured_launches = 0) {
    auto out = output_file(options.output_dir / "metadata.json");
    std::string cpu = environment("PROCESSOR_IDENTIFIER");
    if (cpu.empty()) {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line))
            if (line.rfind("model name", 0) == 0) { cpu = line.substr(line.find(':') + 1); break; }
    }
    auto host = environment("COMPUTERNAME");
    if (host.empty()) host = environment("HOSTNAME");
#if defined(_WIN32)
    const std::string os = "Windows";
#elif defined(__APPLE__)
    const std::string os = "macOS";
#else
    const std::string os = "Linux/Unix";
#endif
    const bool gpu = options.variant.rfind("cuda-", 0) == 0 && !options.prepare_only;
    out << "{\n  \"schema_version\": 1,\n  \"version\": " << quote(MATMUL_VERSION)
        << ",\n  \"mode\": " << quote(options.prepare_only ? "prepare" : (options.profile_only ? "profile" : "benchmark"))
        << ",\n  \"variant\": " << quote(options.variant) << ",\n  \"n\": " << options.n
        << ",\n  \"seed\": " << options.seed << ",\n  \"input\": " << quote(options.input)
        << ",\n  \"input_hash\": " << quote(hash)
        << ",\n  \"compiler\": " << quote(MATMUL_COMPILER_ID) << ",\n  \"compiler_version\": " << quote(MATMUL_COMPILER_VERSION)
        << ",\n  \"build_type\": " << quote(MATMUL_BUILD_TYPE) << ",\n  \"build_flags\": " << quote(MATMUL_BUILD_FLAGS)
        << ",\n  \"cxx_standard\": 17,\n  \"openmp_version\": " << _OPENMP
        << ",\n  \"core_fp_policy\": \"FP32 multiply/accumulate; no fast-math; CPU contraction disabled; GPU --fmad=false\""
        << ",\n  \"cuda_enabled\": "
#ifdef MATMUL_HAS_CUDA
        << "true"
#else
        << "false"
#endif
        << ",\n  \"cuda_compiler\": "
#ifdef MATMUL_HAS_CUDA
        << quote(MATMUL_CUDA_COMPILER_ID)
        << ",\n  \"cuda_compiler_version\": " << quote(MATMUL_CUDA_COMPILER_VERSION)
        << ",\n  \"cuda_architectures\": " << quote(MATMUL_CUDA_ARCHITECTURES)
        << ",\n  \"cuda_build_flags\": " << quote(MATMUL_CUDA_BUILD_FLAGS)
        << ",\n  \"cuda_standard\": 17"
#else
        << "null,\n  \"cuda_compiler_version\": null,\n  \"cuda_architectures\": null,\n  \"cuda_build_flags\": null,\n  \"cuda_standard\": null"
#endif
        << ",\n  \"hardware_threads\": " << std::thread::hardware_concurrency()
        << ",\n  \"omp_num_procs\": " << omp_get_num_procs()
        << ",\n  \"threads_requested\": " << (options.variant == "omp" ? std::to_string(options.threads) : (gpu ? "null" : "1"))
        << ",\n  \"threads_actual\": " << (gpu || options.prepare_only ? "null" : std::to_string(actual))
        << ",\n  \"tile\": " << (gpu ? std::to_string(options.tile) : "null")
        << ",\n  \"warmup\": " << options.warmup << ",\n  \"repeats\": " << options.repeats
        << ",\n  \"setup_ms\": " << json_number(setup_ms) << ",\n  \"reference_ms\": " << json_number(reference_ms)
        << ",\n  \"reference_source\": " << quote(source) << ",\n  \"reference_hash\": " << (ref_hash.empty() ? "null" : quote(ref_hash))
        << ",\n  \"source_commit\": " << (environment("MATMUL_SOURCE_COMMIT").empty() ? "null" : quote(environment("MATMUL_SOURCE_COMMIT")))
        << ",\n  \"cpu_model\": " << quote(cpu) << ",\n  \"host\": " << quote(host) << ",\n  \"os\": " << quote(os)
        << ",\n  \"omp_environment\": {\"OMP_NUM_THREADS\": " << quote(environment("OMP_NUM_THREADS"))
        << ", \"OMP_PROC_BIND\": " << quote(environment("OMP_PROC_BIND"))
        << ", \"OMP_PLACES\": " << quote(environment("OMP_PLACES"))
        << ", \"OMP_THREAD_LIMIT\": " << quote(environment("OMP_THREAD_LIMIT")) << "}"
        << ",\n  \"device\": " << (device.empty() ? "null" : quote(device))
        << ",\n  \"cuda_runtime_version\": " << (gpu ? std::to_string(runtime) : "null")
        << ",\n  \"cuda_driver_version\": " << (gpu ? std::to_string(driver) : "null")
        << ",\n  \"profiling\": {\n"
        << "    \"enabled\": " << boolean(options.profile_only)
        << ",\n    \"capture_api\": " << (options.profile_only ? quote("cudaProfilerStart/cudaProfilerStop") : "null")
        << ",\n    \"scope\": " << (options.profile_only ? quote(options.profile_scope) : "null")
        << ",\n    \"captured_launches\": " << captured_launches
        << ",\n    \"launch_count_semantics\": " << (options.profile_only ? quote("application launches; external profilers may replay launches for metric collection") : "null")
        << ",\n    \"captured_operations\": " << (options.profile_only && options.profile_scope == "operation" ? captured_launches : 0)
        << ",\n    \"capture_scope\": " << (options.profile_only ? quote(options.profile_scope == "kernel" ?
               "resident-input selected kernel launches and checked device completion only" :
               "sequential complete H2D(A,B), selected kernel, D2H(C) and checked completion operations") : "null")
        << ",\n    \"excluded_from_capture\": " << (options.profile_only ? quote(options.profile_scope == "kernel" ?
               "input/reference generation, context/allocation/initial upload, resident warmup, D2H output download, validation and artifact writes" :
               "input/reference generation, context/allocation/initial upload, resident warmup, validation and artifact writes") : "null")
        << ",\n    \"output_validation\": " << (options.profile_only ? quote("each resident warmup output before capture; the final captured output after capture") : "null")
        << ",\n    \"benchmark_rows_written\": " << (options.profile_only ? "false" : "null") << "\n  }"
        << ",\n  \"timing_scopes\": {\n"
        << "    \"cpu_ms\": \"multiplication and OpenMP completion; monotonic host clock\",\n"
        << "    \"kernel_ms\": \"one resident-input launch; CUDA events and event completion\",\n"
        << "    \"operation_ms\": \"separate complete H2D + launch + D2H operation; monotonic host clock\",\n"
        << "    \"setup_ms\": \"input generation + output allocation + optional CUDA context/device/event allocation and initial upload; once per process\",\n"
        << "    \"reference_ms\": \"FP64 reference calculation or read, excluded from all compute timings\"\n  }\n}\n";
}
void write_csv(const Options& options, const std::string& hash, const std::vector<Trial>& trials,
               double setup_ms, bool include_rows) {
    auto out = output_file(options.output_dir / "timings.csv");
    out << "variant,n,threads_requested,threads_actual,tile,seed,input_hash,trial,cpu_ms,kernel_ms,operation_ms,setup_ms,validation_passed,max_abs_error,relative_frobenius_error,atol,rtol\n";
    if (!include_rows) return;
    out << std::setprecision(17);
    const bool gpu = options.variant.rfind("cuda-", 0) == 0;
    for (std::size_t i = 0; i < trials.size(); ++i) {
        const auto& trial = trials[i];
        out << options.variant << ',' << options.n << ',';
        if (!gpu) out << (options.variant == "omp" ? options.threads : 1);
        out << ',';
        if (!gpu) out << trial.threads_actual;
        out << ',';
        if (gpu) out << options.tile;
        out << ',' << options.seed << ',' << hash << ',' << (i + 1) << ',';
        if (gpu) out << ',' << trial.kernel_ms << ',' << trial.operation_ms;
        else out << trial.cpu_ms << ",,";
        out << ',' << setup_ms << ',' << boolean(trial.validation.passed) << ','
            << trial.validation.max_abs_error << ',' << trial.validation.relative_frobenius_error << ','
            << options.atol << ',' << options.rtol << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") { help(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << "matmul_bench " MATMUL_VERSION " " MATMUL_COMPILER_ID " " MATMUL_COMPILER_VERSION "\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        fs::create_directories(options.output_dir);
        invalidate_previous_results(options);
        // Clear performance rows before work, so a failed rerun cannot retain old timings.
        if (!options.prepare_only) write_csv(options, "", {}, 0, false);
        const auto setup_start = Clock::now();
        const auto inputs = load_inputs(options);
        std::vector<float> c(options.prepare_only ? 0 : matmul::checked_elements(options.n));
        double setup_ms = elapsed_ms(setup_start);
        const auto hash = matmul::input_hash(inputs);
        if (options.save_inputs || options.prepare_only) {
            write_binary(options.output_dir / "A.f32", inputs.a);
            write_binary(options.output_dir / "B.f32", inputs.b);
        }
        if (options.prepare_only) {
            write_manifest(options, hash, false);
            write_metadata(options, hash, setup_ms, 0, "none", "", 0);
            std::cout << "{\"prepared\":true,\"n\":" << options.n << ",\"input_hash\":" << quote(hash)
                      << ",\"output_dir\":" << quote(fs::absolute(options.output_dir).u8string()) << "}\n";
            return 0;
        }
        const auto reference_start = Clock::now();
        const auto reference = options.reference.empty() ? matmul::reference_fp64(inputs)
            : read_reference(options.reference, c.size());
        const double reference_ms = elapsed_ms(reference_start);
        const std::string source = options.reference.empty() ? "C++ FP64 i-k-j" : fs::absolute(options.reference).u8string();
        const auto ref_hash = reference_hash(reference);
        std::string device;
        int runtime = 0, driver = 0;
#ifdef MATMUL_HAS_CUDA
        std::unique_ptr<matmul::GpuRunner> gpu;
        if (options.variant.rfind("cuda-", 0) == 0) {
            gpu = std::make_unique<matmul::GpuRunner>(options.n, options.tile, inputs.a.data(), inputs.b.data());
            setup_ms += gpu->setup_ms();
            device = gpu->device_name();
            runtime = gpu->runtime_version();
            driver = gpu->driver_version();
        }
#endif
        auto run = [&]() {
            Trial trial;
#ifdef MATMUL_HAS_CUDA
            if (gpu) {
                const auto timings = gpu->run(options.variant == "cuda-basic" ? matmul::GpuVariant::Basic : matmul::GpuVariant::Tiled, c.data());
                trial.kernel_ms = timings.kernel_ms;
                trial.operation_ms = timings.operation_ms;
                trial.threads_actual = 0;
            } else
#endif
            {
                const auto start = Clock::now();
                if (options.variant == "serial") matmul::multiply_serial(inputs, c);
                else trial.threads_actual = matmul::multiply_openmp(inputs, c, options.threads);
                trial.cpu_ms = elapsed_ms(start);
            }
            trial.validation = matmul::validate(c, reference, options.atol, options.rtol);
            return trial;
        };
        matmul::Validation overall;
        int checked = 0, actual_threads = 0;
        auto collect = [&](const Trial& trial) {
            ++checked;
            overall.passed = overall.passed && trial.validation.passed;
            overall.all_finite = overall.all_finite && trial.validation.all_finite;
            overall.failed_elements += trial.validation.failed_elements;
            overall.max_abs_error = std::max(overall.max_abs_error, trial.validation.max_abs_error);
            overall.relative_frobenius_error = std::max(overall.relative_frobenius_error, trial.validation.relative_frobenius_error);
            actual_threads = trial.threads_actual;
        };
        std::vector<Trial> trials;
        int captured_launches = 0;
#ifdef MATMUL_HAS_CUDA
        if (options.profile_only) {
            const auto variant = options.variant == "cuda-basic" ? matmul::GpuVariant::Basic : matmul::GpuVariant::Tiled;
            for (int i = 0; i < options.warmup; ++i) {
                gpu->run_resident(variant, c.data());
                Trial warmup;
                warmup.threads_actual = 0;
                warmup.validation = matmul::validate(c, reference, options.atol, options.rtol);
                collect(warmup);
            }
            // Profile only a kernel whose warmup outputs passed correctness.
            if (overall.passed) {
                gpu->profile(variant, options.repeats, c.data(), options.profile_scope == "kernel" ?
                             matmul::GpuProfileScope::Kernel : matmul::GpuProfileScope::Operation);
                captured_launches = options.repeats;
                Trial captured;
                captured.threads_actual = 0;
                captured.validation = matmul::validate(c, reference, options.atol, options.rtol);
                collect(captured);
            }
        } else
#endif
        {
            for (int i = 0; i < options.warmup; ++i) collect(run());
            for (int i = 0; i < options.repeats; ++i) { trials.push_back(run()); collect(trials.back()); }
        }
        write_binary(options.output_dir / "C.f32", c);
        write_manifest(options, hash, true);
        write_validation(options, overall, source, checked);
        write_metadata(options, hash, setup_ms, reference_ms, source, ref_hash, actual_threads, device, runtime, driver, captured_launches);
        write_csv(options, hash, trials, setup_ms, overall.passed && !options.profile_only);
        std::cout << "{\"validation_passed\":" << boolean(overall.passed) << ",\"variant\":" << quote(options.variant)
                  << ",\"mode\":" << quote(options.profile_only ? "profile" : "benchmark")
                  << ",\"n\":" << options.n << ",\"input_hash\":" << quote(hash)
                  << ",\"max_abs_error\":" << json_number(overall.max_abs_error)
                  << ",\"relative_frobenius_error\":" << json_number(overall.relative_frobenius_error)
                  << ",\"measured_trials\":" << trials.size() << ",\"captured_launches\":" << captured_launches
                  << ",\"output_dir\":" << quote(fs::absolute(options.output_dir).u8string()) << "}\n";
        return overall.passed ? 0 : 3;
    } catch (const std::exception& error) {
        std::cerr << "matmul_bench: " << error.what() << '\n';
        return 2;
    }
}
