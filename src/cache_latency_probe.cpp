// Dependent random loads through one slot per 64-byte line. Independent of GEMM.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

struct alignas(64) Slot {
    std::uint32_t next;
};
static_assert(sizeof(Slot) == 64, "One node must occupy one cache line");

int main() {
#ifdef _WIN32
    // The recorded Windows cache map identifies group 0, CPU 0.
    if (!SetThreadAffinityMask(GetCurrentThread(), 1)) {
        std::cerr << "Cannot pin probe to logical CPU 0\n";
        return 1;
    }
#endif
    using Clock = std::chrono::steady_clock;
    std::cout << "working_set_kib,seed,trial,dependent_loads,elapsed_ns,ns_per_load\n";
    for (auto kib : {16u, 256u, 4096u, 65536u}) {
        const auto count = kib * 1024 / sizeof(Slot);
        std::vector<Slot> ring(count);
        std::vector<std::uint32_t> order(count);
        std::iota(order.begin(), order.end(), 0u);
        std::mt19937 gen(42);
        std::shuffle(order.begin(), order.end(), gen);
        for (std::size_t i = 0; i < count; ++i) {
            ring[order[i]].next = order[(i + 1) % count];
        }
        const volatile Slot* slots = ring.data();
        std::uint32_t pos = order.front();
        for (std::size_t i = 0; i < count; ++i) pos = slots[pos].next;
        const auto loads = std::max<std::size_t>(count * 2, 1u << 20);
        for (int trial = 1; trial <= 5; ++trial) {
            const auto start = Clock::now();
            for (std::size_t i = 0; i < loads; ++i) pos = slots[pos].next;
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start).count();
            if (pos != order.front() || elapsed <= 0) return 2;
            std::cout << kib << ",42," << trial << ',' << loads << ',' << elapsed << ','
                      << std::fixed << std::setprecision(4) << double(elapsed) / loads << '\n';
        }
    }
}
