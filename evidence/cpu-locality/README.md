# CPU locality evidence

| Record | What it measures |
| --- | --- |
| [Native campaign (Windows Core i7)](native-20261125/) | Windows Core i7-12700H elapsed matrix-multiplication time, observed OpenMP teams, per-worker row intervals and durations, full-output checks and host cache inventory. |
| [Apple Silicon M5 campaign](apple-silicon-m5-20261125/) | macOS Apple Silicon M5 elapsed matrix-multiplication time across N=256, 512, 1024, 2048, OpenMP thread scaling (1, 2, 4, 8), tile blocking (16, 32, 64, 128), full-output FP64 checks and host cache inventory. |
| [Cache model](cache-model.csv) | Instruction-level Cachegrind events for one N=256 serial multiplication per loop order or tile size in a separate Linux build. `Dr` and `Dw` count modeled reads and writes. `D1mr` and `D1mw` count modeled first-level data-cache misses. `DLmr` and `DLmw` count read and write misses at the modeled last level. |
| [Model metadata](cache-model-metadata.json) and [Cachegrind records](cachegrind-records.zip) | Compiler, cache geometry, source and archive checksums, per-run counters and logs. |
| [Measured source files](measured-source.zip) | The exact bytes identified by the native campaign and cache-model source hashes, including the Windows line endings of the measured CMake file. Use this copy for byte-level verification across platforms. |
| [Dependent loads (Windows)](dependent-loads.csv) | Twenty raw native Windows pointer-chase trials on logical CPU 0. One randomized cycle per footprint and one dependent load per 64-byte slot. `ns_per_load` divides elapsed wall-clock nanoseconds by the load count. |
| [Dependent loads (Apple M5)](dependent-loads-apple-m5.csv) | Raw native Apple Silicon M5 pointer-chase trials measuring L1 (1.7 ns), L2 (3.9 ns), SLC (8.3 ns), and DRAM (66.9 ns) median latency. |

The native campaign, cache model and pointer chase answer different questions. Use the native GEMM trials for speedups, the model to examine locality, and the pointer chase to compare effective load latency across footprints. See [Intel Windows Study](../../docs/LOCALITY_AND_TILE_STUDY.md), [Apple Silicon M5 Study](../../docs/CPU_LOCALITY_APPLE_SILICON_M5_STUDY.md), and [macOS Run Instructions](../../docs/MAC_LOCAL_RUN_INSTRUCTIONS.md).

