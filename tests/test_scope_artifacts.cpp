#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>

std::string read(const std::filesystem::path& path) {
    std::ifstream stream(path); if (!stream) throw std::runtime_error("Missing " + path.string());
    std::ostringstream out; out << stream.rdbuf(); return out.str();
}
void field(const std::string& text, const std::string& key, const std::string& value) {
    if (!std::regex_search(text, std::regex("\"" + key + "\"\\s*:\\s*" + value + "\\s*[,}]")))
        throw std::runtime_error("Unexpected " + key);
}
int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Expected directory and test case");
        const std::filesystem::path directory = argv[1]; const std::string mode = argv[2];
        std::istringstream csv(read(directory / "timings.csv")); std::string line;
        if (!std::getline(csv,line) || line.find("resident_makespan_ms") == std::string::npos)
            throw std::runtime_error("Missing updated timing header");
        while (std::getline(csv,line)) if (line.find_first_not_of("\r\n\t ") != std::string::npos)
            throw std::runtime_error("Invalid/instrumented run retained timing rows");
        if (mode == "runtime") {
            if (std::filesystem::exists(directory / "validation.json")) throw std::runtime_error("Runtime failure retained validation");
        } else {
            const auto validation = read(directory / "validation.json");
            if (mode == "resident" || mode == "operation") {
                field(validation,"passed","false");
                field(validation,"resident_validation_passed",mode == "resident" ? "false" : "true");
                field(validation,"operation_validation_passed",mode == "operation" ? "false" : "true");
            } else {
                const auto metadata = read(directory / "metadata.json");
                const bool inactive = mode == "inactive";
                field(validation,"passed","true");
                field(metadata,"devices_active",inactive ? "1" : "2");
                field(metadata,"captured_launches",inactive ? "2" : "4");
                field(metadata,"captured_launches_per_device","2");
                field(metadata,"captured_operations",inactive ? "0" : "2");
                field(metadata,"benchmark_rows_written","false");
            }
        }
        std::cout << "Host-double scope rejection/capture contract passed\n"; return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
