#include "gpu_execution.hpp"
#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
int main() {
    try {
        require(matmul::detail::active_partitions(1) == std::vector<std::size_t>{1}, "N=1 partition");
        require(matmul::detail::active_partitions(17) == std::vector<std::size_t>({0, 1}), "Odd partition");
        std::atomic<int> finished{0};
        bool caught = false;
        try {
            matmul::detail::coordinated_workers(2, [](std::size_t) {}, [&](std::size_t i) {
                if (i == 0) throw std::runtime_error("worker failure");
                std::this_thread::sleep_for(std::chrono::milliseconds(10)); ++finished;
            });
        } catch (const std::runtime_error&) { caught = true; }
        require(caught && finished == 1, "Worker error did not propagate after sibling join");
        caught = false; finished = 0;
        try {
            matmul::detail::coordinated_workers(2, [](std::size_t i) {
                if (i == 1) throw std::runtime_error("preparation failure");
            }, [&](std::size_t) { ++finished; });
        } catch (const std::runtime_error&) { caught = true; }
        require(caught && finished == 0, "Failed preparation dispatched work");
        const auto elapsed = matmul::detail::coordinated_workers(2, [](std::size_t) {}, [&](std::size_t i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(i ? 25 : 5)); ++finished;
        });
        require(finished == 2 && elapsed >= 20, "Makespan omitted slow worker completion");
        std::cout << "Worker failure propagation, coordinated makespan and inactive partition checks passed\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
