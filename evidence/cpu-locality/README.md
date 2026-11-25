# CPU locality evidence

| Record | What it measures |
| --- | --- |
| [Native campaign](native-20261125/) | Windows Core i7-12700H elapsed matrix-multiplication time, observed OpenMP teams, per-worker row intervals and durations, full-output checks and host cache inventory. |
| [Cache model](cache-model.csv) | Instruction-level Cachegrind events for one N=256 serial multiplication per loop order or tile size in a separate Linux build. `Dr` and `Dw` count modeled reads and writes. `D1mr` and `D1mw` count modeled first-level data-cache misses. `DLmr` and `DLmw` count read and write misses at the modeled last level. |
| [Model metadata](cache-model-metadata.json) and [Cachegrind records](cachegrind-records.zip) | Compiler, cache geometry, source and archive checksums, per-run counters and logs. |
| [Measured source files](measured-source.zip) | The exact bytes identified by the native campaign and cache-model source hashes, including the Windows line endings of the measured CMake file. Use this copy for byte-level verification across platforms. |
| [Dependent loads](dependent-loads.csv) | Twenty raw native Windows pointer-chase trials on logical CPU 0. One randomized cycle per footprint and one dependent load per 64-byte slot. `ns_per_load` divides elapsed wall-clock nanoseconds by the load count. |

The native campaign, cache model and pointer chase answer different questions. Use the native GEMM trials for speedups, the model to examine locality, and the pointer chase to compare effective load latency across footprints. The [study](../../docs/LOCALITY_AND_TILE_STUDY.md) gives the numerical results, limitations and reproduction commands.
