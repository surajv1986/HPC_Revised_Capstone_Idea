# Matrix locality and tile size

The November 25 follow-up asks how much elapsed time changes when the arithmetic stays the same but the order of memory references changes. The CPU experiment uses a Core i7-12700H. The CUDA tile experiment uses a laptop RTX 3050 Ti. The [original two-T4 campaign](../evidence/completion/README.md) supplies the one-versus-two-device comparison. Each speedup in this study must use trials from the same machine, input, and timing scope.

## Measured CPU comparison

The Windows study used GCC 15.1 at -O3 on the Core i7-12700H. The process could use logical CPUs 0, 2, 4, 6, 8 and 10, one per performance core. OpenMP requested 1, 2, 4 or 6 workers. Windows scheduled each worker within that set. Each of the 90 configurations had one warm-up and five timed trials per sweep. The second sweep reversed the order. The table reports the median of all ten trials. All 180 full-output NumPy FP64 checks passed.

Times in milliseconds:

| N | Serial ijk | Serial ikj | Serial block 32 | OMP4 ijk | OMP4 ikj | OMP4 block 32 |
| --- | --- | --- | --- | --- | --- | --- |
| 256 | 13.02 | 2.53 | 2.06 | 3.39 | 0.75 | 0.64 |
| 512 | 182.92 | 20.32 | 22.82 | 54.58 | 8.16 | 6.38 |
| 1024 | 3,467.30 | 148.64 | 176.04 | 829.17 | 46.97 | 59.28 |

At N=1024, interchanging the serial loops changed the median from 3,467.30 to 148.64 ms (23.33×). At four threads, applying block 32 to ikj changed the median from 46.97 to 59.28 ms. The raw results include four block sizes and every worker’s elapsed time.

For example, in the first measured N=1024, block-32, four-thread trial, each worker owned 256 rows. Workers 0 through 3 took 51.73, 53.56, 51.81, 51.29 ms respectively. The team finished in 53.83 ms. Worker intervals overlap; adding them would overstate elapsed time.

[Native timings, per-worker intervals, independent validation and hardware inventory](../evidence/cpu-locality/native-20261125/)

At N=1024, the table below holds the matrix size fixed and varies the observed OpenMP team and block width. Compare across a row to see the effect of blocking at fixed concurrency, or down a column to see the effect of adding workers. Each entry is a median team time in milliseconds.

| Workers | ijk | ikj | Block 16 | Block 32 | Block 64 | Block 128 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2,781.64 | 152.70 | 237.07 | 179.15 | 146.53 | 130.44 |
| 2 | 1,467.84 | 83.23 | 125.60 | 109.94 | 79.32 | 72.05 |
| 4 | 829.17 | 46.97 | 73.16 | 59.28 | 42.53 | 41.90 |
| 6 | 649.79 | 31.95 | 53.01 | 39.27 | 33.98 | 33.93 |

At N=1024, six workers running unblocked ikj took 31.95 ms, a 4.65× speedup over serial ikj. Among the four serial block sizes, 128 was fastest in the forward sweep and 64 in the reverse sweep. Cache capacity alone does not determine the best block size. The serial `ijk` medians at N=1024 were 3,806.84 ms in the forward sweep and 3,383.34 ms in the reverse sweep. Run order and laptop conditions can affect timings. The raw trials and per-sweep quartiles show the spread behind the pooled medians.

## Reading a column of B

All three matrices use row-major FP32 storage. The address of B[k,j] is its base address plus `4*(k*N+j)` bytes. In the inner loop of `ijk` the next k advances the address by **4N bytes**, or N elements. For N=1024 that is 4,096 bytes. A 64-byte cache line holds 16 adjacent FP32 values. During that dot product only one value from each visited line is needed. Whether the next column can reuse those lines depends on capacity, set conflicts and the other data competing for the cache.

Interchanging j and k makes j the inner loop. The program holds A[i,k] in a scalar and walks along rows of B and C. Blocking subdivides the same loops so that several output rows can reuse a region of B. OpenMP assigns disjoint output rows to workers. Compare serial `ijk` with threaded `ijk` to measure threading first, compare threaded `ijk` with threaded `ikj` at fixed team size to isolate access order, then add blocking at the same thread count. Within each dot product k still increases. All CPU locality variants include clearing their own output rows in the timed region.

## Time, storage and traffic

For an N-by-N product all variants perform N³ multiply-accumulates, conventionally reported as approximately 2N³ FLOPs. CPU arithmetic work is Θ(N³). With P workers, balanced work per worker is roughly N³/P; elapsed time also includes memory stalls and parallel overhead. Three FP32 matrices occupy **12N² bytes** on the host. The following costs describe multiplication. FP64 reference arrays, retained results, profiler instrumentation and benchmark logs have their own storage outside the kernel.

| Approach | Source-level work on matrix elements | Additional storage or working set |
| --- | --- | --- |
| Serial or row-parallel `ijk` | Per output element, N reads from A and N from B, then one store to C. The accumulator can stay in a register. | Constant scratch per worker, Θ(P) in total for the threaded version and its timing records. |
| Serial or row-parallel `ikj` | Source loops load A once per (i,k), then read B and update C for each of N³ terms. The locality study also clears N² outputs once. | Constant scratch per worker; better sequential access at the cost of repeatedly updating C. |
| Serial or row-parallel blocked `ikj` | B and C still take part in each inner update. A[i,k] can be loaded once per column tile, giving N²⌈N/b⌉ logical A loads with tile width b. | Three full square tiles span about 12b² bytes per active worker. They are regions of the existing matrices. The algorithm allocates no tile copies. Partial tiles and cache conflicts change the live footprint. |
| Basic CUDA | Each output thread requests up to 2N operand elements and writes one result. Caches and coalescing affect transactions. | Device A, B and C occupy 12N² bytes in addition to host buffers; constant scalar state per thread. |
| Tiled CUDA, one GPU | Cooperative tile loads request roughly 2N³/t global operand elements for tile-aligned N and width t. Output writes total N². The arithmetic uses the staged values repeatedly. | 8t² bytes of shared memory per thread block for the two FP32 tiles, plus per-thread registers and the three device matrices. |
| Tiled CUDA, two GPUs | Each worker receives its rows of A, the full B and returns its rows of C. For one transfer-inclusive invocation with two active GPUs this moves 16N² host/device bytes, compared with 12N² on one GPU. | Across two devices, partitioned A and C plus two copies of B occupy 16N² device bytes. Both devices also use per-block shared memory. |

These are logical references. Vector instructions, register reuse, write allocation and the cache hierarchy determine physical traffic. For example, a repeated source-level C update may hit in L1. The [single-device CUDA programming guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) describes cooperative tile reuse.

## Cache sizes, simulated misses and measured load latency

Windows reports 48 KiB L1 data and 1.25 MiB L2 on the performance core containing logical CPU 0. Logical CPUs 0 and 1 share those caches. All 20 logical CPUs share 24 MiB of L3; cache lines are 64 bytes. The processor also has efficiency cores with a different cache layout. For b=16, 32, 64 and 128, the three-tile estimates are **3, 12, 48 and 192 KiB** per worker. At b=64 the estimate already uses the entire nominal L1D. Equal capacity gives no guarantee of a fit in the available cache sets.

For a separate cold-cache simulation, Linux GCC built the same serial kernels under WSL at `-O3 -march=x86-64 -ffp-contract=off`. Cachegrind 3.22 counted one whole multiplication at N=256 including output clearing and wrapper overhead. Instrumentation excluded input preparation and reference checks. The model uses the P-core L1I, L1D and shared last-level geometry. Cachegrind simulates first and last levels, omitting the intermediate L2, hardware prefetch and competing threads. The Windows timings use a different binary. [Cachegrind manual](https://valgrind.org/docs/manual/cg-manual.html)

| N=256 serial | Modeled data references | L1 data misses | L1 data hit rate |
| --- | ---: | ---: | ---: |
| ijk | 30,019,139 | 16,922,845 | 43.63% |
| ikj | 17,239,108 | 1,061,406 | 93.84% |
| Block 16 | 17,727,872 | 93,294 | 99.47% |
| Block 32 | 15,104,160 | 105,878 | 99.30% |
| Block 64 | 13,934,240 | 1,357,094 | 90.26% |
| Block 128 | 13,380,900 | 1,202,974 | 91.01% |

The simulation supports the proposed mechanism for these kernels. Hardware cache hit/miss rates for the live Windows GEMMs remain unmeasured. The [event counts](../evidence/cpu-locality/cache-model.csv) include reads (Dr), writes (Dw), and first- and last-level read/write misses. The L1 data miss fraction is (D1mr + D1mw)/(Dr + Dw). All six configurations used identical inputs and passed the FP64 check.

A second native Windows experiment pinned one thread to logical CPU 0. It followed a randomized cycle with one dependent load per 64-byte slot, warmed the full cycle, and timed five traversals of at least one million loads each. Median observed time per load was **1.72 ns** at 16 KiB, **4.02 ns** at 256 KiB, **103.20 ns** at 4 MiB and **120.98 ns** at 64 MiB. The 4 MiB trials ranged from 42.27 to 109.67 ns. These are effective pointer-chase times under the recorded conditions. They include address calculation, translation and possible OS interruption. They cannot be assigned to individual cache hits or multiplied by the GEMM’s modeled misses to predict its runtime. [Raw latency trials](../evidence/cpu-locality/dependent-loads.csv)

## Reproduce the timing studies

Create a fresh optimized CPU build from the repository root. These commands show the GCC single-config route. On this Windows host use the tested UCRT64 GCC environment, append `.exe` to executable paths, and select one allowed logical processor per performance core.

```bash
cmake -S . -B build-locality -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" -DMATMUL_ENABLE_CPU_LOCALITY=ON
cmake --build build-locality --parallel 4
ctest --test-dir build-locality --output-on-failure
python scripts/run_cpu_locality.py --binary build-locality/cpu_locality_bench --sizes 256 512 1024 --threads 1 2 4 6 --blocks 16 32 64 128 --warmup 1 --repeats 5 --sweeps 2 --cpu-list 0 2 4 6 8 10 --output-dir results/locality-raw --evidence-dir results/locality-evidence
```

The CPU list above is specific to the reference laptop. On a different host choose a suitable allowed set, or omit `--cpu-list` to inherit OS affinity, and select the thread counts accordingly. Fresh directories prevent overwriting earlier runs. The runner retains team wall time and each worker’s row interval and useful work duration on every trial. Per-worker wall intervals exclude the final barrier and can overlap. Different workers may run on different eligible cores across trials.

For the optional CUDA study, configure a Release CUDA build using the [project setup](GPU_AND_PROFILING.md). Run `python scripts/run_tile_sweep.py --binary build-gpu/matmul_bench --tiles 8,16,32 --sizes 256,512,1024 --repeats 5 --output-dir results/cuda-tiles-new`. Adjust the executable path to your build. Each width undergoes a device-resource check and an odd-size correctness check before timing. Both the resident and the transfer-inclusive results are validated. The existing frozen core grid continues to use tile 16.

## Reproduce the cache experiments

Build the optional CPU targets with `-DMATMUL_ENABLE_CPU_LOCALITY=ON` and run `cache_latency_probe` to get its CSV on standard output. The Windows build pins its thread to logical CPU 0. On Linux choose an allowed CPU using `taskset` if pinning is desired. The checked-in latency sample used native MSYS2 GCC 15.1.0 with `-O3 -std=c++17` on Windows. To recreate the cache model on x86-64 Linux with GCC, OpenMP and Valgrind 3.22 or later (including development headers), run this from the repository root:

```bash
python3 scripts/model_cpu_cache.py --output-dir results/cache-model-new
```

## Measured single-GPU comparison

Kernel times in milliseconds on one RTX 3050 Ti Laptop GPU (five trials per cell):

| N | Tile 8 (ms) | Tile 16 (ms) | Tile 32 (ms) |
| --- | --- | --- | --- |
| 256 | 0.129 | 0.075 | 0.105 |
| 512 | 0.646 | 0.516 | 0.542 |
| 1024 | 4.902 | 3.741 | 4.396 |

At N=1024, tile 16 gave the shortest median kernel time (3.741 ms). Its complete operation took 5.257 ms including transfers. Block width changes reuse, the number of threads per block and shared memory demand together. The timings establish their combined effect on this GPU. The tile-8 and tile-32 kernels passed the numerical and partial-tile checks. The earlier two-T4 sanitizer evidence applies to the fixed tile-16 campaign.

[GPU trials and validation](../evidence/gpu-tile-sweep/)

![Median resident kernel and transfer-inclusive operation time for three CUDA tile widths](../evidence/gpu-tile-sweep/tile_sweep.png)

## Accelerator scope

The original CUDA comparison measured a 1.51–2.25× kernel speedup for 16-wide tiles over basic CUDA on one Tesla T4. With the inputs resident, the measured one-to-two T4 speedup was 1.84× at N=1024 and 0.85× at N=2048. Each comparison uses the two-T4 core session. The small N=256 timeline showed sequential kernels. There is no captured timeline at N=1024 or 2048 from which to infer the cause of the scaling reversal.

A TPU would answer a different question about a compiler-generated matrix multiplication. The native CPU binary targets x86-64, CUDA compiles kernels for a specific NVIDIA SM architecture, and a Google v5e TPU uses matrix-multiply units (MXUs) driven by a TPU compiler. A fair follow-up would record the actual allocation and software stack, operand and accumulator precisions, reference error, compilation time, synchronized steady-state time and input/output copies. On TPU the common BF16 multiply with FP32 accumulation can change the output error relative to this FP32 experiment. The team's suggestion of “v5” does not establish which device a session actually received. [TPU v5e architecture](https://docs.cloud.google.com/tpu/docs/v5e) · [TPU numerical formats](https://docs.cloud.google.com/tpu/docs/bfloat16)

For this follow-up, fixed CPU row ownership isolates locality. Static/dynamic/guided scheduling, MPI, and pinned-memory pipelines each change another variable and remain possible separate experiments. The rubric supports the numerical evidence and analysis already collected for dense GEMM.
