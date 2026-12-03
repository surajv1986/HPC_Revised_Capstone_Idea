# Historical reported summary pending raw evidence

Campaign: `/kaggle/working/hpc_run_20261107T065746Z-d7995b/core/benchmark/benchmark.csv`.

The repository retains summary tables and figures for this reported Kaggle campaign. Raw benchmark rows, source/build manifests, full validation records and matching profiler/sanitizer captures were unavailable when this report was regenerated. Values below are reported summaries, not independently verified results.

The summary describes **28 configurations** and **40 timing-scope rows**. Under the stated five-repeat policy, this would imply **140 measured trials**; the actual accepted raw count remains unverified.

The reported host is NVIDIA Tesla T4 on Kaggle. Hardware details, binary identity and successful tool outcomes must be checked against the original downloadable campaign rather than inferred from captions or file names.

## Timing interpretation

CPU compute includes multiplication and OpenMP completion. Single-GPU event time covers a resident kernel. The resident host makespan includes dispatch through completion. Transfer-inclusive operation includes H2D, kernel and D2H. Maximum/per-device event intervals have no aggregate throughput or collaborative scaling ratio. Each timing scope is a separate observation; subtracting times from separate executions does not measure transfer time.

CPU speedup divides serial compute by OpenMP compute. GPU offload speedup divides serial compute by transfer-inclusive operation. Basic/tiled event speedup uses matched single-GPU event scope. Multi-device scaling requires matched resident host makespans from one session and active device identities. Different sessions cannot establish that scaling.

## Summary values

| Variant | N | Threads / active devices | Scope | Trials | Median ms | IQR ms | GFLOPS | Speedup | Baseline |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| cuda-basic | 256 | unrecorded | gpu_kernel | 5 | 0.147424 | 0.004896 | 227.605 |  |  |
| cuda-basic | 256 | unrecorded | gpu_transfer_inclusive | 5 | 0.38826 | 0.025695 | 86.4226 | 58.7095 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 256 | unrecorded | gpu_max_device_interval | 5 | 0.068928 | 0.000928 |  |  |  |
| cuda-multi | 256 | unrecorded | gpu_transfer_inclusive | 5 | 0.368967 | 0.074924 | 90.9416 | 61.7793 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 256 | unrecorded | gpu_kernel | 5 | 0.063552 | 0.000448003 | 527.984 | 2.31974 | cuda-basic_gpu_kernel |
| cuda-tiled | 256 | unrecorded | gpu_transfer_inclusive | 5 | 0.300657 | 0.00039 | 111.604 | 75.8157 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 256 | 1 | cpu_compute | 5 | 25.3554 | 0.958834 | 1.32337 | 0.899002 | serial_cpu_compute |
| omp | 256 | 2 | cpu_compute | 5 | 27.4574 | 11.9246 | 1.22206 | 0.830179 | serial_cpu_compute |
| omp | 256 | 4 | cpu_compute | 5 | 17.5186 | 1.46195 | 1.91536 | 1.30116 | serial_cpu_compute |
| serial | 256 | 1 | cpu_compute | 5 | 22.7945 | 0.075083 | 1.47204 | 1 | serial_cpu_compute |
| cuda-basic | 512 | unrecorded | gpu_kernel | 5 | 1.18915 | 0.00246394 | 225.737 |  |  |
| cuda-basic | 512 | unrecorded | gpu_transfer_inclusive | 5 | 2.03657 | 0.022858 | 131.807 | 111.319 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 512 | unrecorded | gpu_max_device_interval | 5 | 0.317344 | 0.001248 |  |  |  |
| cuda-multi | 512 | unrecorded | gpu_transfer_inclusive | 5 | 1.12776 | 0.094035 | 238.025 | 201.026 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 512 | unrecorded | gpu_kernel | 5 | 0.5944 | 0.000800014 | 451.607 | 2.00059 | cuda-basic_gpu_kernel |
| cuda-tiled | 512 | unrecorded | gpu_transfer_inclusive | 5 | 1.44732 | 0.026262 | 185.471 | 156.642 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 512 | 1 | cpu_compute | 5 | 249.265 | 3.47644 | 1.07691 | 0.909513 | serial_cpu_compute |
| omp | 512 | 2 | cpu_compute | 5 | 108.708 | 1.34701 | 2.46933 | 2.08549 | serial_cpu_compute |
| omp | 512 | 4 | cpu_compute | 5 | 92.7898 | 2.79899 | 2.89294 | 2.44326 | serial_cpu_compute |
| serial | 512 | 1 | cpu_compute | 5 | 226.71 | 8.84789 | 1.18405 | 1 | serial_cpu_compute |
| cuda-basic | 1024 | unrecorded | gpu_kernel | 5 | 7.85373 | 0.00291204 | 273.435 |  |  |
| cuda-basic | 1024 | unrecorded | gpu_transfer_inclusive | 5 | 10.8795 | 0.14059 | 197.387 | 280.024 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 1024 | unrecorded | gpu_max_device_interval | 5 | 2.94678 | 0.00604796 |  |  |  |
| cuda-multi | 1024 | unrecorded | gpu_transfer_inclusive | 5 | 5.09196 | 0.470321 | 421.74 | 598.301 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 1024 | unrecorded | gpu_kernel | 5 | 3.68675 | 0.003232 | 582.487 | 2.13026 | cuda-basic_gpu_kernel |
| cuda-tiled | 1024 | unrecorded | gpu_transfer_inclusive | 5 | 6.89231 | 0.308101 | 311.577 | 442.018 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 1024 | 1 | cpu_compute | 5 | 3135.62 | 64.0101 | 0.684866 | 0.971586 | serial_cpu_compute |
| omp | 1024 | 2 | cpu_compute | 5 | 1343.84 | 35.9518 | 1.59802 | 2.26704 | serial_cpu_compute |
| omp | 1024 | 4 | cpu_compute | 5 | 4598.44 | 261.162 | 0.467003 | 0.662514 | serial_cpu_compute |
| serial | 1024 | 1 | cpu_compute | 5 | 3046.53 | 193.165 | 0.704895 | 1 | serial_cpu_compute |
| cuda-basic | 2048 | unrecorded | gpu_kernel | 5 | 35.7588 | 3.99875 | 480.438 |  |  |
| cuda-basic | 2048 | unrecorded | gpu_transfer_inclusive | 5 | 48.7861 | 1.44822 | 352.147 | 1810.76 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 2048 | unrecorded | gpu_max_device_interval | 5 | 15.9705 | 4.88963 |  |  |  |
| cuda-multi | 2048 | unrecorded | gpu_transfer_inclusive | 5 | 23.8007 | 5.43667 | 721.822 | 3711.65 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 2048 | unrecorded | gpu_kernel | 5 | 20.1 | 0.549217 | 854.72 | 1.77904 | cuda-basic_gpu_kernel |
| cuda-tiled | 2048 | unrecorded | gpu_transfer_inclusive | 5 | 31.5722 | 1.53659 | 544.145 | 2798.02 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 2048 | 1 | cpu_compute | 5 | 90862.7 | 127.722 | 0.189075 | 0.972234 | serial_cpu_compute |
| omp | 2048 | 2 | cpu_compute | 5 | 45803.9 | 212.828 | 0.375075 | 1.92865 | serial_cpu_compute |
| omp | 2048 | 4 | cpu_compute | 5 | 44861.6 | 708.882 | 0.382953 | 1.96916 | serial_cpu_compute |
| serial | 2048 | 1 | cpu_compute | 5 | 88339.8 | 221.821 | 0.194475 | 1 | serial_cpu_compute |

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
