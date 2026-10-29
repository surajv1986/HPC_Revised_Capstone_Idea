#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
std::string read(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot read " + path.string());
    std::ostringstream result;
    result << stream.rdbuf();
    return result.str();
}
void require_json_value(const std::string& text, const std::string& key, const std::string& value) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*" + value + "\\s*[,}]");
    if (!std::regex_search(text, pattern))
        throw std::runtime_error("Missing or unexpected JSON field: " + key);
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Expected result directory and profile scope");
        const std::filesystem::path directory = argv[1];
        const std::string scope = argv[2];
        const auto metadata = read(directory / "metadata.json");
        const auto validation = read(directory / "validation.json");
        require_json_value(metadata, "mode", "\\\"profile\\\"");
        require_json_value(metadata, "scope", "\\\"" + scope + "\\\"");
        require_json_value(metadata, "captured_launches", "2");
        require_json_value(metadata, "captured_operations", scope == "operation" ? "2" : "0");
        require_json_value(metadata, "benchmark_rows_written", "false");
        require_json_value(validation, "passed", "true");
        require_json_value(validation, "checked_calls", "2");
        if (std::filesystem::file_size(directory / "C.f32") != 17 * 17 * sizeof(float))
            throw std::runtime_error("Profile output matrix has the wrong size");
        std::istringstream csv(read(directory / "timings.csv"));
        std::string line;
        if (!std::getline(csv, line) || line.rfind("variant,n,", 0) != 0)
            throw std::runtime_error("Missing benchmark CSV header");
        while (std::getline(csv, line))
            if (line.find_first_not_of("\r\n\t ") != std::string::npos)
                throw std::runtime_error("Instrumented profile wrote a benchmark timing row");
        std::cout << "Profile output validated and contains no benchmark timing rows\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Profile artifact failure: " << error.what() << '\n';
        return 1;
    }
}
