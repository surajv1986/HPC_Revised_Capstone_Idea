# Measured CPU locality study on 25 November 2026

This is a separate native Windows experiment on the laptop, using the opt-in `cpu_locality_bench` target. It does not replace or combine the Kaggle results. The complete campaign ran from 04:03:04 to 04:06:16 UTC on 25 November 2026.

The campaign accepted **900 measured trials across 180 configuration attempts**, with **2,520 individual worker records** and **180 independent full-matrix NumPy FP64 checks**. There are 90 distinct configurations, each measured once in forward order and once in reverse order, with one warm-up and five measured trials per attempt. All outputs passed the fixed `atol=rtol=0.001` check. Maximum absolute error was `8.416080497397616e-05`.

## Host and controls

- Intel Core i7-12700H, native Windows 11, GCC 15.1.0, Release with actual `-O3 -DNDEBUG -ffp-contract=off -fopenmp` target flags. See [the generated build flags](build.json).
- The runner applied process affinity mask `0x555`, selecting logical processors **0, 2, 4, 6, 8 and 10**, one hardware thread on each of six higher-performance physical cores. Child benchmarks inherit that allowance. Individual OpenMP thread IDs were not pinned to specific processors.
- OpenMP requested and observed 1, 2, 4 or 6 workers. Row ownership is fixed, contiguous and balanced in all variants; this experiment does not compare scheduling policies.
- Sizes 256, 512 and 1024; `ijk`, contiguous-inner-loop `ikj`, and `ii,kk,jj,i,k,j` blocking with blocks 16, 32, 64 and 128. FP32 inputs/output and ascending-k accumulation use the same seed and input hash for matched products.
- AC connected, battery saver off, Balanced power plan. Frequencies, temperatures and background OS activity were not controlled or measured. The reverse sweep exposes order-related variation rather than proving independent replication on another occasion.

## Observed cache capacity and sharing

The [inventory](inventory.json) records the Windows `GetLogicalProcessorInformationEx` output, including logical processor masks. Cache capacities are API observations, not latency or miss measurements.

| Cache | Capacity | Sharing relevant to this experiment |
| --- | ---: | --- |
| Performance-core L1 data | 48 KiB, 64-byte lines, 12-way | One physical core's two SMT processors; only one sibling is in the measurement allowance |
| Performance-core L2 | 1.25 MiB, 64-byte lines, 10-way | One physical core's two SMT processors |
| Efficiency-core L1 data | 32 KiB | Per efficiency core, outside the measurement allowance |
| Efficiency-cluster L2 | 2 MiB | Four efficiency cores, outside the measurement allowance |
| Unified L3 | 24 MiB, 64-byte lines, 12-way | All twenty logical processors on the package |

The `3 * block^2 * sizeof(float)` three-tile capacity model is 3, 12, 48 and 192 KiB for blocks 16, 32, 64 and 128. This is a model of three tiles, not the complete dynamic working set or measured traffic. Cache conflicts, other data, compiler vectorization and loop overhead also matter. In particular, block 64 filling a 48 KiB L1 by this formula does not guarantee optimal performance.

Structure documentation: [cache relationship](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-cache_relationship), [core relationship and efficiency class](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-processor_relationship).

## Serial medians and order variation

Times are milliseconds. Each cell is **forward / reverse** median, with five trials in each sweep. Complete quartiles and IQR are in [summary.csv](summary.csv); all individual timings are in [benchmark.csv](benchmark.csv).

| N | ijk | ikj | Block 16 | Block 32 | Block 64 | Block 128 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 11.841 / 14.972 | 2.586 / 2.525 | 3.301 / 3.390 | 1.811 / 2.441 | 1.749 / 2.221 | 1.909 / 2.016 |
| 512 | 276.309 / 99.988 | 20.955 / 19.604 | 33.270 / 33.401 | 21.940 / 22.949 | 19.829 / 21.076 | 18.725 / 15.754 |
| 1024 | 3806.837 / 3383.341 | 147.642 / 167.041 | 252.651 / 253.861 | 169.893 / 179.320 | 142.978 / 142.889 | 129.643 / 145.824 |

At N=1024, changing `ijk` to `ikj` reduced median time by **25.78x forward** and **20.25x reverse**. Block 32 was slower than `ikj` in both sweeps. The fastest serial block at this size changed from 128 forward to 64 reverse. The large N=512 `ijk` shift demonstrates why both sweeps and all raw trials are retained. Runtime observations alone do not identify the cause of that drift.

## OpenMP and individual worker durations

For `ikj` at N=1024, median team times were:

| Workers | Forward median / IQR (ms) | Reverse median / IQR (ms) |
| ---: | ---: | ---: |
| 1 | 154.890 / 6.334 | 149.573 / 9.011 |
| 2 | 80.531 / 1.503 | 86.712 / 2.660 |
| 4 | 47.591 / 2.662 | 46.424 / 2.249 |
| 6 | 31.513 / 0.576 | 32.998 / 0.580 |

The six-worker useful-duration max/min ratio was 1.044 forward and 1.064 reverse for this `ikj` case. Corresponding `ijk` ratios were 1.107 and 1.099, while blocked cases varied with block/order. See [per_thread.csv](per_thread.csv) for every row assignment and duration. These are elapsed useful-work durations before the final team wait, including OS preemption; they are not CPU utilization and must not be summed to obtain team wall time. They diagnose uneven progress but do not measure exact barrier-wait time or prove its cause.

## Counters, data and reproduction

No native hardware performance counters were collected. `perf`, VTune, PCM and LIKWID were absent from PATH; Windows Performance Recorder was present but was not used to establish cache-miss or bandwidth evidence. The separate neighboring Cachegrind model and dependent-load probe, if used, have their own source, assumptions and timing scopes.

The reviewer-facing files stay open as CSV/JSON. [configuration_records.zip](configuration_records.zip) retains 1,260 original per-configuration metadata, validation, timing and log files. [configuration_records.json](configuration_records.json) gives their member hashes; [SHA256.json](SHA256.json) hashes the compact snapshot. Large A/B/C files remain under the ignored `build-cpu-locality-measured-20261125/runs/` tree. Every final output and input is hashed in [independent_validation.json](independent_validation.json).

The measured tree was dirty while these new files were being prepared. [campaign.json](campaign.json) records exact relevant source-file hashes and the binary digest, and the runner verified they were unchanged throughout the campaign. Historical HEAD alone is not claimed to identify the new uncommitted implementation.

From the project root, build the opt-in Release target with explicit compiler optimization flags, then choose **new** output/evidence paths:

```powershell
cmake -S . -B build-cpu-locality-new -G "MinGW Makefiles" -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" -DMATMUL_ENABLE_CUDA=OFF -DMATMUL_ENABLE_CPU_LOCALITY=ON
cmake --build build-cpu-locality-new --target cpu_locality_bench
python scripts/run_cpu_locality.py --binary build-cpu-locality-new/cpu_locality_bench.exe --output-dir results/cpu-locality-new --evidence-dir evidence/cpu-locality/new-campaign --sizes 256 512 1024 --blocks 16 32 64 128 --threads 1 2 4 6 --warmup 1 --repeats 5 --sweeps 2 --cpu-list 0 2 4 6 8 10
```

The example CPU list belongs to this observed host. On another host select a valid documented allocation or omit `--cpu-list`; do not assume the same logical processor IDs or cache layout.
