#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace matmul { namespace detail {

// Prepare each worker before opening a common dispatch gate. Every started
// worker is joined on preparation, execution, or thread-construction failure.
// A worker exception never escapes a std::thread entry point.
template<class Prepare, class Work>
double coordinated_workers(std::size_t count, Prepare prepare, Work work) {
    if (!count) throw std::invalid_argument("No active GPU workers");
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t ready = 0;
    bool dispatch = false, cancel = false;
    std::vector<std::exception_ptr> errors(count);
    std::vector<std::thread> workers;
    workers.reserve(count);
    auto join = [&]() { for (auto& worker : workers) if (worker.joinable()) worker.join(); };
    try {
        for (std::size_t index = 0; index < count; ++index) {
            workers.emplace_back([&, index]() {
                try { prepare(index); } catch (...) { errors[index] = std::current_exception(); }
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    ++ready;
                    changed.notify_all();
                    changed.wait(lock, [&]() { return dispatch || cancel; });
                    if (cancel) return;
                }
                try { work(index); } catch (...) { errors[index] = std::current_exception(); }
            });
        }
    } catch (...) {
        { std::lock_guard<std::mutex> lock(mutex); cancel = true; }
        changed.notify_all();
        join();
        throw;
    }
    std::chrono::steady_clock::time_point begin;
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&]() { return ready == count; });
        for (const auto& error : errors) if (error) cancel = true;
        begin = std::chrono::steady_clock::now();
        dispatch = !cancel;
    }
    changed.notify_all();
    join();
    const auto end = std::chrono::steady_clock::now();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

inline std::vector<std::size_t> active_partitions(std::size_t n) {
    if (!n) throw std::invalid_argument("Matrix dimension must be positive");
    return n == 1 ? std::vector<std::size_t>{1} : std::vector<std::size_t>{0, 1};
}

}} // namespace matmul::detail
