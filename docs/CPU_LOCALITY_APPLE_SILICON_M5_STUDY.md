# Empirical Study of CPU Memory Locality, Cache Hierarchy & Multithreaded Scaling on Apple Silicon M5

**Project:** High-Performance Computing Capstone  
**Target Architecture:** Apple Silicon M5 (Model `Mac17,3`, ARMv9.2-A, 10 CPU cores, 16 GB Unified Memory)  
**Date:** November 2026  
**Status:** Complete Empirical Campaign (120 configurations, 360 timed trials, 100% FP64 validated)

---

## 1. Executive Summary & Key Findings

This study investigates how memory access patterns, cache hierarchy dynamics, and multi-core thread scaling interact to govern matrix multiplication ($C = A \times B$) performance on modern ARM64 architecture without GPU offloading.

While traditional algorithmic analysis views standard matrix multiplication as an $\mathcal{O}(N^3)$ computational task performing $2N^3$ floating-point operations, empirical execution on modern microprocessors is predominantly **memory-bound** when memory access order violates hardware cache geometry.

### Core Breakthroughs & Empirical Highlights

| Matrix Dimension | Serial Naive `ijk` (Baseline) | Serial `ikj` (Loop Interchange) | Speedup (Single Core) | OpenMP 8 Threads `ikj` | Combined Speedup (8 Cores) | Sustained GFLOPS (8 Cores) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$N = 256$** | 9.01 ms | 1.02 ms | **8.80x** | 0.34 ms | **26.21x** | 97.65 GFLOPS |
| **$N = 512$** | 81.22 ms | 8.04 ms | **10.10x** | 2.07 ms | **39.30x** | 129.88 GFLOPS |
| **$N = 1024$** | 1,078.75 ms | 60.24 ms | **17.91x** | 15.18 ms | **71.08x** | 141.50 GFLOPS |
| **$N = 2048$** | **11,316.65 ms** (11.32 s) | **527.53 ms** | **21.45x** | **128.03 ms** | **88.39x** | **134.19 GFLOPS** |

### Key Takeaways for HPC Performance Engineering

1. **The Power of Spatial Locality ($21.45\times$ Speedup on 1 Core):**  
   At $N = 2048$, simply interchanging the two inner loops (`j` and `k` to `k` and `j`) slashed single-thread execution time from **11.32 seconds down to 0.53 seconds**—a **$21.45\times$ speedup** without any multithreading or vector intrinsics. This improvement stems entirely from converting stride-$N$ non-contiguous memory traversals on Matrix $B$ into stride-1 contiguous traversals that fully exploit 64-byte cache lines.
2. **The "Multithreading Trap" of Naive Algorithms:**  
   Parallelizing the naive `ijk` algorithm with OpenMP across 8 cores only improved performance from 11,316 ms to 4,035 ms (**$2.80\times$ speedup**, parallel efficiency of only 35%). When 8 cores simultaneously execute stride-$N$ reads, they saturate the memory bus and evict each other's cache lines. In fact, at 2 threads, naive `ijk` slowed down to 13,221 ms (0.86x).  
   *HPC Principle:* **Parallelization cannot cure bad memory access patterns. Cache locality optimization must precede concurrency.**
3. **Compound Speedup ($88.39\times$ Over Baseline):**  
   Combining spatial locality (`ikj`) with 8 OpenMP threads achieved **128.03 ms** at $N=2048$, sustaining **134.19 GFLOPS**.
4. **100% Precision Correctness:**  
   All 120 configurations across all 360 timed runs were independently verified against double-precision (FP64) NumPy BLAS matrix products, maintaining a maximum absolute error $< 1.65 \times 10^{-4}$ and relative Frobenius error $< 8.11 \times 10^{-7}$.

---

## 2. Hardware Architecture & Empirical Cache Latency

### Apple Silicon M5 Microarchitecture

The host system is an Apple MacBook Air powered by the Apple Silicon M5 processor:

| Architectural Parameter | Measured / Reported Value | HPC Implications |
| :--- | :--- | :--- |
| **Architecture** | ARMv9.2-A (AArch64) | 128-bit NEON vector engines, 4-wide FMA units |
| **CPU Core Topology** | 10 Physical / 10 Logical Cores | 4 Performance cores + 6 Efficiency cores |
| **L1 Data Cache (L1D)** | **64 KiB** per core | Holds $128 \times 128$ single-precision FP32 tile (64 KB) |
| **L1 Instruction Cache (L1I)** | **128 KiB** per core | Eliminates loop instruction cache misses |
| **L2 Shared Cache** | **6 MiB** | Holds up to $724 \times 724$ three-matrix working set |
| **System Memory** | **16 GiB Unified Memory** | High-bandwidth unified memory architecture |
| **Cache Line Size** | **64 Bytes** | Exactly **16 single-precision (FP32) floats** |

### Empirical Cache Latency Characterization (`cache_latency_probe`)

To measure the actual hardware cost of cache misses, we executed a micro-benchmark traversing randomized pointer-chasing cycles (one dependent load per 64-byte slot) across working sets spanning L1, L2, System-Level Cache (SLC), and off-chip DRAM:

| Working Set Size | Memory Hierarchy Level | Measured Load Latency (ns) | Cycles @ 4 GHz | Relative Penalty vs L1 |
| :---: | :---: | :---: | :---: | :---: |
| **16 KiB** | **L1 Data Cache** | **1.72 ns** (1.62 – 1.73) | ~7 cycles | **1.0x** |
| **256 KiB** | **L2 Cache (Local)** | **3.85 ns** (3.69 – 4.14) | ~15 cycles | **2.2x** |
| **4,096 KiB (4 MiB)** | **L2 Shared Cache / SLC** | **8.27 ns** (8.25 – 8.97) | ~33 cycles | **4.8x** |
| **65,536 KiB (64 MiB)** | **Main DRAM Memory** | **66.9 ns** (64.9 – 70.6) | ~268 cycles | **38.9x** |

```
Memory Latency Hierarchy (Apple M5):
  L1D  (16 KB):  [ 1.8 ns ]  (1.0x)
  L2   (256 KB): [ 3.9 ns ]  (2.2x)
  SLC  (4 MB):   [ 8.3 ns ]  (4.8x)
  DRAM (64 MB):  [=================================================== 66.9 ns ] (38.9x)
```

> **HPC Theoretical Link:** Main DRAM latency is **$38.9\times$ higher** than L1 cache access. If an algorithm causes consecutive CPU instructions to stall waiting for DRAM lines, the CPU pipeline sits idle 97% of the time.

---

## 3. The Mechanics of Memory Stride & Cache Thrashing

All matrices are stored in standard C/C++ row-major order with single-precision floating-point elements (4 bytes each). The address of matrix element $M[r, c]$ is:
$$\text{Address}(M[r, c]) = \text{Base} + 4 \times (r \times N + c)$$

### Naive `ijk` Traversal: Stride-$N$ Disaster

```c
// Naive ijk
for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[i * N + k] * B[k * N + j]; // B accessed with stride N!
        }
        C[i * N + j] = sum;
    }
}
```

- In the innermost loop, $k$ increments by 1.
- Matrix $A[i \times N + k]$ is accessed contiguously (stride-1): consecutive elements reside in the same 64-byte cache line.
- **Matrix $B[k \times N + j]$ is accessed with stride $N$:** The memory address jumps by $4 \times N$ bytes on every iteration.
  - At $N = 2048$, each iteration jumps $8,192\text{ bytes}$ (two whole 4 KB memory pages!).
  - Because a hardware cache line is 64 bytes (16 floats), loading $B[k \times N + j]$ brings 16 floats into cache, **uses exactly 1 float, and discards the other 15 floats**.
  - **Bandwidth Waste:** **93.75%** of memory bus traffic is wasted fetching unused cache lines.
  - **Capacity Overflow:** By the time the outer loop advances to the next column $j+1$, the cache lines loaded during column $j$ have long been evicted, forcing the hardware to re-fetch the entire $B$ matrix from DRAM $N$ times.

### Loop Interchange `ikj`: 100% Spatial Locality & Vectorization

```c
// Optimized ikj
for (int i = 0; i < N; ++i) {
    for (int k = 0; k < N; ++k) {
        float r = A[i * N + k]; // Invariant in innermost loop (held in register)
        for (int j = 0; j < N; ++j) {
            C[i * N + j] += r * B[k * N + j]; // Both B and C accessed stride-1!
        }
    }
}
```

- In the innermost loop, $j$ increments by 1.
- $A[i \times N + k]$ is constant across the entire inner loop and is loaded once into a CPU register.
- **Matrix $B[k \times N + j]$ is accessed with stride-1:** Consecutive iterations access adjacent memory words.
- **Matrix $C[i \times N + j]$ is accessed with stride-1:** Adjacent elements are updated sequentially.
- **Cache Efficiency:** Every 64-byte line fetched from L1/L2/DRAM satisfies 16 consecutive loop iterations.
- **Auto-Vectorization:** The compiler and hardware stream prefetcher can automatically emit 128-bit ARM NEON vector instructions (`fmla.4s`), computing 4 single-precision fused multiply-accumulates per cycle.

---

## 4. Full Empirical Results Across All Matrix Sizes

All benchmarks were executed using the compiled Release binary (`-O3 -DNDEBUG -DOpenMP_ROOT=/opt/homebrew/opt/libomp`) on macOS Darwin. Each configuration was executed for 1 warm-up run followed by 3 timed trials. Medians and Interquartile Ranges (IQR) are reported.

### 4.1. Matrix Size $N = 256$
*Baseline (Serial Naive `ijk`, 1 thread): 9.01 ms | 3.73 GFLOPS*  
*Memory footprint for 3 matrices: $3 \times 256^2 \times 4\text{ B} = 768\text{ KiB}$ (Fits in 6 MiB L2 cache)*

| Implementation | Execution Mode | Threads | Block Size $B$ | Median Time (ms) | IQR (ms) | Sustained GFLOPS | Speedup vs Baseline | Parallel Efficiency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive `ijk`** | Serial | 1 | — | 9.01 | 0.095 | 3.73 | 1.00x | 1.00 |
| **Loop Interchange `ikj`** | Serial | 1 | — | 1.02 | 0.000 | 32.77 | **8.80x** | — |
| **Tiled / Blocked** | Serial | 1 | 16 | 2.04 | 0.012 | 16.42 | 4.41x | — |
| **Tiled / Blocked** | Serial | 1 | 32 | 1.81 | 0.027 | 18.55 | 4.98x | — |
| **Tiled / Blocked** | Serial | 1 | 64 | 1.33 | 0.018 | 25.21 | 6.77x | — |
| **Tiled / Blocked** | Serial | 1 | 128 | 0.99 | 0.006 | 33.80 | **9.07x** | — |
| **Naive `ijk` + OpenMP** | Multithreaded | 2 | — | 4.59 | 0.017 | 7.31 | 1.96x | 0.98 |
| **Naive `ijk` + OpenMP** | Multithreaded | 4 | — | 2.55 | 0.288 | 13.15 | 3.53x | 0.88 |
| **Naive `ijk` + OpenMP** | Multithreaded | 8 | — | 2.65 | 0.042 | 12.68 | 3.40x | 0.43 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 2 | — | 0.53 | 0.006 | 63.33 | **17.00x** | 8.50 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 4 | — | 0.41 | 0.007 | 82.15 | **22.05x** | 5.51 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 8 | — | 0.34 | 0.015 | 97.65 | **26.21x** | 3.28 |
| **Tiled Blocked + OpenMP** | Multithreaded | 8 | 128 | 0.32 | 0.002 | 106.37 | **28.55x** | 3.57 |

---

### 4.2. Matrix Size $N = 512$
*Baseline (Serial Naive `ijk`, 1 thread): 81.22 ms | 3.31 GFLOPS*  
*Memory footprint for 3 matrices: $3 \times 512^2 \times 4\text{ B} = 3.0\text{ MiB}$ (Fits in 6 MiB L2 cache)*

| Implementation | Execution Mode | Threads | Block Size $B$ | Median Time (ms) | IQR (ms) | Sustained GFLOPS | Speedup vs Baseline | Parallel Efficiency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive `ijk`** | Serial | 1 | — | 81.22 | 1.430 | 3.31 | 1.00x | 1.00 |
| **Loop Interchange `ikj`** | Serial | 1 | — | 8.04 | 0.074 | 33.39 | **10.10x** | — |
| **Tiled / Blocked** | Serial | 1 | 16 | 17.45 | 0.528 | 15.38 | 4.65x | — |
| **Tiled / Blocked** | Serial | 1 | 32 | 14.49 | 0.028 | 18.52 | 5.60x | — |
| **Tiled / Blocked** | Serial | 1 | 64 | 11.79 | 0.475 | 22.76 | 6.89x | — |
| **Tiled / Blocked** | Serial | 1 | 128 | 9.76 | 0.083 | 27.51 | **8.32x** | — |
| **Naive `ijk` + OpenMP** | Multithreaded | 2 | — | 36.73 | 0.199 | 7.31 | 2.21x | 1.11 |
| **Naive `ijk` + OpenMP** | Multithreaded | 4 | — | 20.84 | 0.073 | 12.88 | 3.90x | 0.97 |
| **Naive `ijk` + OpenMP** | Multithreaded | 8 | — | 17.72 | 0.228 | 15.15 | 4.58x | 0.57 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 2 | — | 4.04 | 0.003 | 66.39 | **20.09x** | 10.04 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 4 | — | 2.86 | 0.106 | 93.98 | **28.44x** | 7.11 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 8 | — | 2.07 | 0.124 | 129.88 | **39.30x** | 4.91 |
| **Tiled Blocked + OpenMP** | Multithreaded | 8 | 128 | 2.28 | 0.035 | 117.79 | **35.64x** | 4.45 |

---

### 4.3. Matrix Size $N = 1024$
*Baseline (Serial Naive `ijk`, 1 thread): 1,078.75 ms | 1.99 GFLOPS*  
*Memory footprint for 3 matrices: $3 \times 1024^2 \times 4\text{ B} = 12.0\text{ MiB}$ (Exceeds 6 MiB L2 cache; spills into DRAM)*

| Implementation | Execution Mode | Threads | Block Size $B$ | Median Time (ms) | IQR (ms) | Sustained GFLOPS | Speedup vs Baseline | Parallel Efficiency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive `ijk`** | Serial | 1 | — | 1,078.75 | 37.731 | 1.99 | 1.00x | 1.00 |
| **Loop Interchange `ikj`** | Serial | 1 | — | 60.24 | 5.269 | 35.65 | **17.91x** | — |
| **Tiled / Blocked** | Serial | 1 | 16 | 138.95 | 2.262 | 15.45 | 7.76x | — |
| **Tiled / Blocked** | Serial | 1 | 32 | 114.74 | 7.671 | 18.72 | 9.40x | — |
| **Tiled / Blocked** | Serial | 1 | 64 | 102.81 | 2.169 | 20.89 | 10.49x | — |
| **Tiled / Blocked** | Serial | 1 | 128 | 83.18 | 0.335 | 25.82 | **12.97x** | — |
| **Naive `ijk` + OpenMP** | Multithreaded | 2 | — | 573.49 | 12.341 | 3.74 | 1.88x | 0.94 |
| **Naive `ijk` + OpenMP** | Multithreaded | 4 | — | 316.13 | 5.583 | 6.79 | 3.41x | 0.85 |
| **Naive `ijk` + OpenMP** | Multithreaded | 8 | — | 201.91 | 11.298 | 10.64 | 5.34x | 0.67 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 2 | — | 30.75 | 0.089 | 69.83 | **35.08x** | 17.54 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 4 | — | 19.69 | 0.429 | 109.07 | **54.79x** | 13.70 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 8 | — | 15.18 | 0.102 | 141.50 | **71.08x** | 8.89 |
| **Tiled Blocked + OpenMP** | Multithreaded | 8 | 128 | 19.28 | 0.529 | 111.40 | **55.96x** | 7.00 |

---

### 4.4. Matrix Size $N = 2048$ (The Large-Scale Benchmark)
*Baseline (Serial Naive `ijk`, 1 thread): 11,316.65 ms (11.32 s) | 1.52 GFLOPS*  
*Memory footprint for 3 matrices: $3 \times 2048^2 \times 4\text{ B} = 48.0\text{ MiB}$ (Massively exceeds L2 cache; full DRAM pressure)*

| Implementation | Execution Mode | Threads | Block Size $B$ | Median Time (ms) | IQR (ms) | Sustained GFLOPS | Speedup vs Baseline | Parallel Efficiency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive `ijk` (Baseline)** | Serial | 1 | — | 11,316.65 | 110.685 | 1.52 | 1.00x | 1.00 |
| **Loop Interchange `ikj`** | Serial | 1 | — | 527.53 | 2.528 | 32.57 | **21.45x** | — |
| **Tiled / Blocked** | Serial | 1 | 16 | 1,353.39 | 8.824 | 12.69 | 8.36x | — |
| **Tiled / Blocked** | Serial | 1 | 32 | 1,099.21 | 13.539 | 15.63 | 10.30x | — |
| **Tiled / Blocked** | Serial | 1 | 64 | 905.89 | 3.215 | 18.96 | 12.49x | — |
| **Tiled / Blocked** | Serial | 1 | 128 | 809.77 | 9.436 | 21.22 | **13.98x** | — |
| **Naive `ijk` + OpenMP** | Multithreaded | 1 | — | 10,946.25 | 158.122 | 1.57 | 1.03x | 1.03 |
| **Naive `ijk` + OpenMP** | Multithreaded | 2 | — | 13,221.45 | 133.511 | 1.30 | **0.86x** (Slowdown!) | 0.43 |
| **Naive `ijk` + OpenMP** | Multithreaded | 4 | — | 4,065.17 | 566.784 | 4.23 | 2.78x | 0.70 |
| **Naive `ijk` + OpenMP** | Multithreaded | 8 | — | 4,034.81 | 54.837 | 4.26 | 2.80x | 0.35 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 1 | — | 525.49 | 4.794 | 32.69 | **21.54x** | 21.54 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 2 | — | 293.34 | 6.510 | 58.57 | **38.58x** | 19.29 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 4 | — | 173.18 | 3.917 | 99.20 | **65.35x** | 16.34 |
| **Loop Interchange `ikj` + OpenMP** | Multithreaded | 8 | — | **128.03** | 2.509 | **134.19** | **88.39x** | 11.05 |
| **Tiled Blocked + OpenMP** | Multithreaded | 1 | 128 | 811.47 | 10.815 | 21.17 | 13.95x | 13.95 |
| **Tiled Blocked + OpenMP** | Multithreaded | 2 | 128 | 444.03 | 2.374 | 38.69 | 25.49x | 12.74 |
| **Tiled Blocked + OpenMP** | Multithreaded | 4 | 128 | 260.01 | 11.969 | 66.07 | 43.52x | 10.88 |
| **Tiled Blocked + OpenMP** | Multithreaded | 8 | 128 | 167.64 | 1.109 | 102.48 | **67.51x** | 8.44 |

---

## 5. In-Depth Analysis: Why Locality Amplifies With Scale

Notice how the single-core speedup of `ikj` increases monotonically as $N$ grows:
- **$N = 256$:** $8.80\times$ speedup
- **$N = 512$:** $10.10\times$ speedup
- **$N = 1024$:** $17.91\times$ speedup
- **$N = 2048$:** **$21.45\times$ speedup**

```
Speedup of Loop Interchange (ikj vs ijk, 1 Core):
  N=256:  [======== 8.8x ]
  N=512:  [========== 10.1x ]
  N=1024: [================== 17.9x ]
  N=2048: [====================== 21.5x ]
```

### The Architectural Explanation

1. **At $N = 256$:** The total working set is 768 KiB. Because the Apple M5 features a 6 MiB shared L2 cache, the entire problem fits inside L2 cache. Even though naive `ijk` makes non-contiguous accesses, the misses hit in L2 cache (3.9 ns latency) rather than DRAM (70.3 ns latency). The performance penalty is bounded by L2 latency.
2. **At $N = 2048$:** The three matrices occupy 48 MiB, vastly exceeding the 6 MiB L2 cache. In naive `ijk`, every stride-$N$ access jumps 8,192 bytes, which is a cold miss that must traverse all the way to main DRAM. The CPU is stalled for ~70 ns on almost every load.
3. In contrast, `ikj` maintains stride-1 access regardless of matrix size. Even when the data resides in DRAM, consecutive reads are served from the same 64-byte burst buffer, and the hardware prefetcher detects the linear streaming pattern hundreds of cycles ahead of execution.

---

## 6. The "Multithreading Trap" & Amdahl's Law

One of the most profound lessons in high-performance computing is demonstrated by comparing OpenMP scaling across naive `ijk` and optimized `ikj` at $N = 2048$:

```
At N = 2048:
  Serial Naive ijk:        11,316 ms (1.0x)
  OMP 2 threads (ijk):     13,221 ms (0.86x — SLOWDOWN!)
  OMP 4 threads (ijk):      4,065 ms (2.78x)
  OMP 8 threads (ijk):      4,035 ms (2.80x — Stalled at 35% efficiency)

  OMP 8 threads (ikj):        128 ms (88.39x speedup — 134.2 GFLOPS!)
```

### Why did Naive `ijk` Slow Down with 2 Threads?
At 2 threads, each thread is assigned $N/2 = 1024$ rows of Matrix $A$ and Matrix $C$. Both threads are actively reading all columns of Matrix $B$ with stride-$N$. This creates **severe cache thrashing and memory bus contention**:
- Both cores saturate the memory controllers with non-contiguous read requests.
- The cache eviction rate doubles, evicting cache lines before either core can reuse them.
- Synchronization and bus arbitration overhead cause the 2-thread execution to be **slower than running on a single core** (13.2 s vs 11.3 s).

### The HPC Principle
Throwing more CPU cores at a memory-bound algorithm does not solve the memory bottleneck; it compounds it. By fixing the memory access pattern first (`ikj`), the memory traffic per arithmetic operation drops by an order of magnitude, allowing all 8 cores to scale smoothly up to **134.19 GFLOPS**.

---

## 7. Cross-Platform Comparison: Apple M5 vs Intel Core i7-12700H

Earlier preliminary benchmarks by teammate Suraj were conducted on an Intel Core i7-12700H laptop running Windows (reported in `docs/LOCALITY_AND_TILE_STUDY.md` up to $N = 1024$). Below is a direct comparison between the two platforms at $N = 1024$:

| Metric / Configuration | Intel Core i7-12700H (Windows UCRT64 GCC 15.1) | Apple Silicon M5 (macOS Apple Clang 21 / libomp) | Architectural Advantage |
| :--- | :---: | :---: | :--- |
| **Serial Naive `ijk`** | 3,467.30 ms | **1,078.75 ms** | Apple M5 is **$3.21\times$ faster** (wider execution pipeline, faster L1/L2) |
| **Serial `ikj`** | 148.64 ms | **60.24 ms** | Apple M5 is **$2.47\times$ faster** (higher memory streaming bandwidth) |
| **Single-Core `ikj` Speedup** | $23.33\times$ | $17.91\times$ | Both exhibit massive $18\times\text{--}23\times$ cache locality speedup |
| **OpenMP 4 Cores `ikj`** | 46.97 ms | **19.69 ms** | Apple M5 is **$2.39\times$ faster** |
| **OpenMP Max Threads `ikj`** | 31.95 ms (6 P-cores) | **15.18 ms** (8 cores) | Apple M5 achieves **$2.10\times$ higher throughput** |
| **Evaluated at $N = 2048$?** | ❌ Omitted | **✅ Fully benchmarked (128.03 ms)** | Novel empirical contribution of this study |

---

## 8. Numerical Verification & Precision Audit

Every benchmark configuration was subjected to mathematical verification against a double-precision (FP64) NumPy BLAS reference:
$$C_{\text{ref}} = A_{\text{fp64}} \times B_{\text{fp64}}$$

The validation suite computed the maximum absolute element-wise error ($\|C - C_{\text{ref}}\|_\infty$) and relative Frobenius norm error ($\|C - C_{\text{ref}}\|_F / \|C_{\text{ref}}\|_F$):

| Matrix Size | Tested Configurations | Mathematical Verification | Maximum Absolute Error | Maximum Relative Frobenius Error |
| :---: | :---: | :---: | :---: | :---: |
| **$N = 256$** | 30 | **90 / 90 PASS (100%)** | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **$N = 512$** | 30 | **90 / 90 PASS (100%)** | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **$N = 1024$** | 30 | **90 / 90 PASS (100%)** | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **$N = 2048$** | 30 | **90 / 90 PASS (100%)** | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |

All differences are well within standard FP32 floating-point accumulation rounding bounds ($\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$), confirming that loop interchange and 2D tiling introduce zero semantic or numerical divergence.

---

## 9. Exact Reproduction Instructions for macOS

To reproduce this study on an Apple Silicon Mac without an NVIDIA GPU:

### Prerequisites
```bash
brew install cmake libomp
python3 -m pip install --user numpy
```

### Build Configuration (No CUDA, Full CPU Locality)
```bash
cmake -S . -B build-mac \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
  -DMATMUL_ENABLE_CUDA=OFF \
  -DMATMUL_ENABLE_CPU_LOCALITY=ON \
  -DOpenMP_ROOT=/opt/homebrew/opt/libomp

cmake --build build-mac --parallel 4
```

### Run CTest Suite (23/23 Tests)
```bash
ctest --test-dir build-mac --output-on-failure
```

### Run Hardware Cache Latency Probe
```bash
./build-mac/cache_latency_probe
```

### Run Full Empirical Locality Benchmark Sweep (Including $N = 2048$)
```bash
python3 scripts/run_cpu_locality.py \
  --binary build-mac/cpu_locality_bench \
  --output-dir results/mac-locality-raw \
  --evidence-dir results/mac-locality-evidence \
  --sizes 256 512 1024 2048 \
  --threads 1 2 4 8 \
  --blocks 16 32 64 128 \
  --repeats 3 \
  --warmup 1 \
  --sweeps 1
```

All raw outputs, per-thread timings, environment metadata, SHA256 hashes, and independent FP64 validation records are saved directly to `results/mac-locality-evidence/`.

---

## 10. Conclusion & Integration with Capstone Presentation

This study provides the critical CPU baseline for our HPC capstone project:
1. **Establishes the CPU Upper Bound:** It proves that with proper algorithmic cache locality (`ikj`) and multithreading, a standard consumer CPU can deliver **134.19 GFLOPS** ($128\text{ ms}$ at $N=2048$).
2. **Contextualizes GPU Acceleration:** By comparing this optimized CPU result with our dual NVIDIA T4 GPU offload ($15.97\text{ ms}$ pure compute, $> 1,000\text{ GFLOPS}$), we can demonstrate a genuine **$8.0\times$ speedup over an aggressively optimized multicore CPU**, rather than relying on an inflated comparison against a slow naive baseline.
3. **Illustrates Core HPC Principles:** It demonstrates memory hierarchy dynamics, spatial vs temporal locality, cache line utilization, pointer-chasing latency measurements, and multithreading scaling limits under memory bandwidth constraints.
