#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::string quote(const fs::path& path) { return "\"" + path.string() + "\""; }
int run(std::string command) {
#ifdef _WIN32
    // cmd /c needs an outer pair around a quoted executable plus quoted args.
    command = "\"" + command + "\"";
#endif
    return std::system(command.c_str());
}
std::string read(const fs::path& path) {
    std::ifstream stream(path, std::ios::binary);
    require(bool(stream), "Missing artifact");
    return {std::istreambuf_iterator<char>(stream), {}};
}
std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> result;
    std::istringstream stream(line);
    for (std::string part; std::getline(stream, part, ',');) result.push_back(part);
    return result;
}
void check_rows(const fs::path& directory, std::size_t n, bool serial) {
    std::istringstream timings(read(directory / "timings.csv"));
    std::string line;
    std::getline(timings, line);
    require(line.find("threads_requested,threads_actual") != std::string::npos, "Thread columns absent");
    int count = 0, actual[2] = {0, 0};
    while (std::getline(timings, line)) {
        if (line.empty()) continue;
        const auto values = split(line);
        require(values.size() == 12, "Incorrect timing CSV shape");
        require(count < 2 && std::stoi(values[6]) == count + 1, "Incorrect trial sequence");
        actual[count] = std::stoi(values[5]);
        require(actual[count] >= 1 && actual[count] <= (serial ? 1 : 4), "Incorrect actual threads");
        require(values[9] == "true", "Unvalidated timing row accepted");
        ++count;
    }
    require(count == 2, "Warmups included or trials omitted");
    std::istringstream workers(read(directory / "per_thread.csv"));
    std::getline(workers, line);
    std::size_t end[2] = {0, 0};
    int ids[2] = {0, 0};
    while (std::getline(workers, line)) {
        if (line.empty()) continue;
        const auto values = split(line);
        require(values.size() == 7, "Incorrect per-thread CSV shape");
        const int trial = std::stoi(values[0]) - 1;
        require(trial >= 0 && trial < 2, "Warmup included in thread rows");
        require(std::stoi(values[1]) == ids[trial]++, "Duplicate/missing thread ID");
        require(std::stoull(values[3]) == end[trial], "Discontinuous row ownership");
        end[trial] = std::stoull(values[4]);
        require(std::stoull(values[5]) == end[trial] - std::stoull(values[3]), "Incorrect row count");
    }
    for (int trial = 0; trial < 2; ++trial)
        require(end[trial] == n && ids[trial] == actual[trial], "Incomplete per-thread artifact");
    require(read(directory / "metadata.json").find("\"status\": \"complete\"") != std::string::npos,
            "Missing complete metadata");
    require(read(directory / "validation.json").find("\"checked_calls\": 3") != std::string::npos,
            "Warmup validation not retained");
    require(read(directory / "validation.json").find("\"passed\": true") != std::string::npos,
            "Validation artifact not successful");
    for (const char* filename : {"A.f32", "B.f32", "C.f32"})
        require(fs::file_size(directory / filename) == n * n * 4, "Incorrect raw matrix artifact size");
}
} // namespace

int main(int argc, char** argv) {
    fs::path temporary;
    try {
        require(argc == 2, "Pass the locality executable path");
        temporary = fs::temp_directory_path() / ("cpu-locality-cli-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        require(fs::create_directory(temporary), "Cannot create isolated CLI test directory");
        const std::string binary = quote(fs::absolute(argv[1]));
        const std::string manual = binary + " --mode serial --variant ijk --n 2 --input manual --warmup 1 --repeats 2 --output-dir " + quote(temporary / "manual");
        require(run(manual) == 0, "Manual CLI failed");
        check_rows(temporary / "manual", 2, true);
        const auto before = read(temporary / "manual/timings.csv");
        require(run(manual) != 0, "Existing output silently overwritten");
        require(read(temporary / "manual/timings.csv") == before, "Rejected rerun changed output");
        const std::string ragged = binary + " --mode omp --variant blocked --n 17 --block 7 --threads 4 --warmup 1 --repeats 2 --output-dir " + quote(temporary / "ragged");
        require(run(ragged) == 0, "Ragged CLI failed");
        check_rows(temporary / "ragged", 17, false);
        const std::string invalid = binary + " --mode serial --threads 2 --output-dir " + quote(temporary / "invalid");
        require(run(invalid) != 0 && !fs::exists(temporary / "invalid"), "Invalid CLI accepted or wrote artifacts");
        // Only remove the exact unique directory created by this test.
        fs::remove_all(temporary);
        std::cout << "CPU locality CLI artifacts, warmups, rows, fresh outputs and rejection checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "; retained test evidence: " << temporary << '\n';
        return 1;
    }
}
