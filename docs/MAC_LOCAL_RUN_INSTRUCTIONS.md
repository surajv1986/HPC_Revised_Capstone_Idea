# Local Execution Guide: CPU Memory Locality & Multithreaded Scaling on macOS / Apple Silicon

This document provides clear, reproducible step-by-step instructions for any team member, reviewer, or collaborator to build, validate, and benchmark the CPU memory locality, cache hierarchy, and OpenMP multithreading suite locally on macOS (Apple Silicon M1/M2/M3/M4/M5 or Intel Macs) **without requiring an NVIDIA GPU or CUDA**.

---

## 1. Key Performance Engineering Insights

Before running the benchmarks, here is what this study demonstrates and why these experiments matter for High-Performance Computing:

1. **The $21.45\times$ Spatial Locality Speedup on a Single Core ($N = 2048$):**
   - Naive serial matrix multiplication (`ijk`) takes **11,316.65 ms** (11.32 seconds) on Apple Silicon M5.
   - Simply interchanging the two inner loops to `ikj` drops execution time to **527.53 ms** (**$21.45\times$ speedup** on 1 core).
   - *Why?* A 64-byte hardware cache line holds 16 single-precision (FP32) floats. In naive `ijk`, Matrix $B$ is accessed with stride $N$ ($8,192\text{ bytes}$ jump per iteration at $N=2048$). The CPU loads 16 floats into cache, uses only 1, and discards 15 (**$93.75\%$ memory bus traffic wasted**). In `ikj`, both $B$ and $C$ are traversed with stride-1 (contiguous), achieving $100\%$ cache line utilization and enabling automatic 128-bit ARM NEON vectorization.

2. **The "Multithreading Trap" of Memory-Bound Algorithms:**
   - Parallelizing naive `ijk` across 8 OpenMP threads achieves only a **$2.80\times$ speedup** (efficiency stalls at $35\%$). At 2 threads, performance actually drops to 13,221 ms (0.86x slowdown) due to memory bus saturation and cache line thrashing between cores.
   - *HPC Principle:* **Concurrency cannot fix a memory bottleneck. Cache locality optimization must precede parallel scaling.**

3. **Compound Speedup ($88.39\times$ Over Baseline):**
   - Combining spatial locality (`ikj`) with 8 OpenMP threads slashes runtime from **11,316 ms down to 128.03 ms**, sustaining **134.19 GFLOPS**.

4. **Empirical Cache Latency Characterization (`cache_latency_probe`):**
   - Pointer-chasing latency measurements on Apple M5:
     - **L1D Cache (16 KiB):** **$1.8\text{ ns}$** (~7 cycles)
     - **L2 Cache (256 KiB):** **$3.9\text{ ns}$** (~16 cycles)
     - **System-Level Cache (4 MiB):** **$7.8\text{ ns}$** (~32 cycles)
     - **Off-chip DRAM (64 MiB):** **$70.3\text{ ns}$** (~280 cycles)
   - DRAM access is **$38.4\times$ slower** than L1, demonstrating physically why stride-$N$ DRAM traversals cripple performance.

---

## 2. Environment Prerequisites

Ensure you have Homebrew and Python 3 installed on your Mac:

```bash
# 1. Install CMake and OpenMP runtime (libomp)
brew install cmake libomp

# 2. Install NumPy for independent FP64 validation
python3 -m pip install numpy
```

> **Note on Apple Clang & OpenMP:**  
> The default Apple Clang compiler (`/usr/bin/clang++`) supports OpenMP compiler directives (`-fopenmp`), but macOS does not include the OpenMP runtime library. Passing `-DOpenMP_ROOT=/opt/homebrew/opt/libomp` instructs CMake to link against Homebrew's LLVM `libomp`.

---

## 3. Step-by-Step Build & Validation

Execute all commands from the repository root:

### Step 1: Configure CMake for macOS (CPU-Only Mode)
```bash
cmake -S . -B build-mac \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
  -DMATMUL_ENABLE_CUDA=OFF \
  -DMATMUL_ENABLE_CPU_LOCALITY=ON \
  -DOpenMP_ROOT=/opt/homebrew/opt/libomp
```

### Step 2: Compile All Targets
```bash
cmake --build build-mac --parallel 4
```
This builds:
- `cpu_locality_bench` (Micro-benchmark harness for `ijk`, `ikj`, and 2D tiled kernels)
- `cache_latency_probe` (Hardware pointer-chasing latency probe)
- `matmul_bench` (Main baseline benchmark)
- All CTest unit test executables

### Step 3: Run the Test Suite (23 Tests)
Verify that all unit tests and GPU-execution mocks pass cleanly:
```bash
ctest --test-dir build-mac --output-on-failure
```
*Expected output:* `100% tests passed, 0 tests failed out of 23`.

---

## 4. Running the Hardware & Benchmark Experiments

### Experiment 1: Measure Hardware Cache Latencies
Run the pointer-chasing probe to measure L1, L2, and DRAM access latencies on your specific CPU:
```bash
./build-mac/cache_latency_probe
```

### Experiment 2: Run the Full Locality & OpenMP Benchmark Sweep
Run the automated Python driver across all matrix sizes ($N \in \{256, 512, 1024, 2048\}$), thread counts ($p \in \{1, 2, 4, 8\}$), and block sizes ($B \in \{16, 32, 64, 128\}$):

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

*What this does:*
- Runs 120 unique configurations with 3 timed trials each (360 total benchmark runs).
- Records wall time, per-thread active durations, and system load.
- Validates every trial against an independent FP64 NumPy BLAS reference ($A_{\text{fp64}} \times B_{\text{fp64}}$).
- Automatically exports machine inventory (`sysctl` cache topology), SHA256 checksums, and summary CSVs into `results/mac-locality-evidence/`.

### Experiment 3: Print Formatted Markdown Summary Tables
To view the aggregated medians, IQRs, sustained GFLOPS, and speedups in clean Markdown tables:
```bash
python3 scripts/print_summary_table.py
```

---

## 5. Artifact & Evidence Locations

| File / Directory | Description |
| :--- | :--- |
| **`docs/CPU_LOCALITY_APPLE_SILICON_M5_STUDY.md`** | Detailed academic report containing all measured data, analysis, and cross-platform comparison with Intel Core i7. |
| **`docs/MAC_LOCAL_RUN_INSTRUCTIONS.md`** | This setup and execution guide. |
| **`evidence/cpu-locality/apple-silicon-m5-20261125/`** | Tracked empirical evidence package: `summary.csv`, `benchmark.csv`, `independent_validation.json` (100% PASS), `inventory.json`, and `SHA256.json`. |
| **`evidence/cpu-locality/dependent-loads-apple-m5.csv`** | Empirical pointer-chasing latency measurements from L1 to DRAM. |
| **`scripts/print_summary_table.py`** | Standalone utility script to parse and format the benchmark evidence. |

---

## 6. macOS Compatibility Fixes Implemented

For reference, the following adaptations were made in the repository to support macOS Darwin:
1. **Darwin Cache Topology Detection:**  
   Added `darwin_topology()` in `scripts/run_cpu_locality.py` using `sysctl -n hw.l1dcachesize` and `hw.l2cachesize` to detect Apple Silicon cache geometry.
2. **Graceful Affinity Fallback:**  
   macOS Darwin does not support POSIX `os.sched_setaffinity()`. Added a runtime feature check in `set_cpu_affinity()` so macOS cleanly falls back to standard Darwin OS thread scheduling.
3. **Python 3.9 Compatibility:**  
   Removed unsupported `newline="\n"` arguments from `Path.write_text()` in `scripts/run_cpu_locality.py` and `scripts/report_results.py`.
