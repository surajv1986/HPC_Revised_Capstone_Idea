# Historical reported summary pending raw evidence

Campaign: `/kaggle/working/hpc_run_20261107T051422Z-26f8f6/core/benchmark/benchmark.csv`.

The repository retains summary tables and figures for this reported Kaggle campaign. Raw benchmark rows, source/build manifests, full validation records and matching profiler/sanitizer captures were unavailable when this report was regenerated. Values below are reported summaries, not independently verified results.

The summary describes **24 configurations** and **32 timing-scope rows**. Under the stated five-repeat policy, this would imply **120 measured trials**; the actual accepted raw count remains unverified.

The reported host is NVIDIA Tesla T4 on Kaggle. Hardware details, binary identity and successful tool outcomes must be checked against the original downloadable campaign rather than inferred from captions or file names.

## Timing interpretation

CPU compute includes multiplication and OpenMP completion. Single-GPU event time covers a resident kernel. The resident host makespan includes dispatch through completion. Transfer-inclusive operation includes H2D, kernel and D2H. Maximum/per-device event intervals have no aggregate throughput or collaborative scaling ratio. Each timing scope is a separate observation; subtracting times from separate executions does not measure transfer time.

CPU speedup divides serial compute by OpenMP compute. GPU offload speedup divides serial compute by transfer-inclusive operation. Basic/tiled event speedup uses matched single-GPU event scope. Multi-device scaling requires matched resident host makespans from one session and active device identities. Different sessions cannot establish that scaling.

## Summary values

| Variant | N | Threads / active devices | Scope | Trials | Median ms | IQR ms | GFLOPS | Speedup | Baseline |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| cuda-basic | 256 | unrecorded | gpu_kernel | 5 | 0.169376 | 0.001056 | 198.106 |  |  |
| cuda-basic | 256 | unrecorded | gpu_transfer_inclusive | 5 | 0.403433 | 0.002777 | 83.1723 | 52.7161 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 256 | unrecorded | gpu_kernel | 5 | 0.066432 | 0.000928 | 505.094 | 2.54961 | cuda-basic_gpu_kernel |
| cuda-tiled | 256 | unrecorded | gpu_transfer_inclusive | 5 | 0.300187 | 0.006696 | 111.778 | 70.8472 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 256 | 1 | cpu_compute | 5 | 23.0324 | 1.63567 | 1.45684 | 0.923369 | serial_cpu_compute |
| omp | 256 | 2 | cpu_compute | 5 | 25.3611 | 4.04212 | 1.32307 | 0.838584 | serial_cpu_compute |
| omp | 256 | 4 | cpu_compute | 5 | 18.1033 | 5.40636 | 1.8535 | 1.17478 | serial_cpu_compute |
| serial | 256 | 1 | cpu_compute | 5 | 21.2674 | 0.255737 | 1.57774 | 1 | serial_cpu_compute |
| cuda-basic | 512 | unrecorded | gpu_kernel | 5 | 1.18736 | 0.000319958 | 226.078 |  |  |
| cuda-basic | 512 | unrecorded | gpu_transfer_inclusive | 5 | 2.00769 | 0.032463 | 133.703 | 101.343 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 512 | unrecorded | gpu_kernel | 5 | 0.541472 | 0.00182402 | 495.751 | 2.19284 | cuda-basic_gpu_kernel |
| cuda-tiled | 512 | unrecorded | gpu_transfer_inclusive | 5 | 1.41085 | 0.04738 | 190.265 | 144.216 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 512 | 1 | cpu_compute | 5 | 208.649 | 4.387 | 1.28654 | 0.97516 | serial_cpu_compute |
| omp | 512 | 2 | cpu_compute | 5 | 102.207 | 4.40391 | 2.62639 | 1.99073 | serial_cpu_compute |
| omp | 512 | 4 | cpu_compute | 5 | 83.2373 | 4.1499 | 3.22494 | 2.44441 | serial_cpu_compute |
| serial | 512 | 1 | cpu_compute | 5 | 203.466 | 1.72148 | 1.31931 | 1 | serial_cpu_compute |
| cuda-basic | 1024 | unrecorded | gpu_kernel | 5 | 9.25517 | 0.0122881 | 232.031 |  |  |
| cuda-basic | 1024 | unrecorded | gpu_transfer_inclusive | 5 | 11.6993 | 1.0472 | 183.557 | 261.801 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 1024 | unrecorded | gpu_kernel | 5 | 4.29917 | 0.00207996 | 499.511 | 2.15278 | cuda-basic_gpu_kernel |
| cuda-tiled | 1024 | unrecorded | gpu_transfer_inclusive | 5 | 6.90502 | 0.076751 | 311.003 | 443.572 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 1024 | 1 | cpu_compute | 5 | 3025.68 | 63.712 | 0.709752 | 1.01229 | serial_cpu_compute |
| omp | 1024 | 2 | cpu_compute | 5 | 1264.79 | 2.1663 | 1.6979 | 2.42165 | serial_cpu_compute |
| omp | 1024 | 4 | cpu_compute | 5 | 4412.57 | 6.70532 | 0.486674 | 0.694125 | serial_cpu_compute |
| serial | 1024 | 1 | cpu_compute | 5 | 3062.88 | 23.4778 | 0.701133 | 1 | serial_cpu_compute |
| cuda-basic | 2048 | unrecorded | gpu_kernel | 5 | 34.6879 | 0.719265 | 495.27 |  |  |
| cuda-basic | 2048 | unrecorded | gpu_transfer_inclusive | 5 | 48.6596 | 2.33537 | 353.062 | 1382.83 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 2048 | unrecorded | gpu_kernel | 5 | 20.6078 | 0.434559 | 833.657 | 1.68324 | cuda-basic_gpu_kernel |
| cuda-tiled | 2048 | unrecorded | gpu_transfer_inclusive | 5 | 31.7058 | 1.57596 | 541.852 | 2122.26 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 2048 | 1 | cpu_compute | 5 | 82428.3 | 188.196 | 0.208422 | 0.816323 | serial_cpu_compute |
| omp | 2048 | 2 | cpu_compute | 5 | 39009.5 | 200.078 | 0.440402 | 1.72492 | serial_cpu_compute |
| omp | 2048 | 4 | cpu_compute | 5 | 38757.1 | 81.1915 | 0.443271 | 1.73615 | serial_cpu_compute |
| serial | 2048 | 1 | cpu_compute | 5 | 67288.1 | 105.377 | 0.255318 | 1 | serial_cpu_compute |

## Profiler evidence and interpretation

No matching raw profiler/sanitizer records accompany this report. No clean sanitizer, concurrent-kernel, measured bandwidth or occupancy claim follows from this report.

An arithmetic-intensity load model is not measured DRAM traffic. A DRAM roof needs matching device-specific peak sources. For the previously quoted 8100 GFLOP/s and 300 GB/s, the ridge is **27 FLOP/B**; a modeled intensity near 4 lies below that ridge. Cache, PCIe topology and bandwidth explanations remain hypotheses without matching counters or traces. Basic CUDA accesses neighboring B columns across neighboring threads, so a blanket globally-uncoalesced explanation is unsupported.

## Reproduction and acceptance

Retrieve or run a clean pinned source revision on the selected GPU host. Save the complete source/config/binary identities, raw CSV, independent validation, command logs, actual device allocation and separate tool captures. Run all comparison baselines in the same session, repeat the campaign, then regenerate this report from the accepted raw CSV. Do not substitute the 29 October WSL/laptop campaign for these reported Kaggle campaigns.

Generate a new report with:

```bash
python scripts/report_results.py --input RUN/core/benchmark/benchmark.csv --metadata RUN/core/benchmark/metadata.json --profile-dir RUN/profiles --output RUN/report.md
python scripts/archive_results.py --run-dir RUN --label reviewed-campaign --evidence-root evidence
```

Optional multi-GPU work must first pass boundary/failure handling and explicit multi-device profiling acceptance. A core-only build/report remains a valid four-version route under the current working scope.
