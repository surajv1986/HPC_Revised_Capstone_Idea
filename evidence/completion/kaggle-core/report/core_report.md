# Validated raw campaign report

Campaign: `2026-11-13T06:53:02.363569+00:00`.

The supplied raw CSV contains **28 configurations** and **140 numerically accepted measured trials**. Their 68 summary rows distinguish timing scopes and are not additional configurations.

Source commit: `ef6bcbc473fb665d7b9e4de79da561a6803917d9`. Source dirty: `False`. Source tree SHA256: `655a367b6b674ee47f3d723d449c4935497aa49ca64bf8d8cb6325a0fa940df9`. Binary SHA256: `70698904b92b7c633208a4a5782e5b56f4238886b4587671d14e870fcb61de36`.

Numerical acceptance and recorded identities apply to this campaign. Profiler, sanitizer, repeatability and independent reproduction require their own matching artifacts. A dirty source is not a final experiment freeze.

## Timing interpretation

CPU compute includes multiplication and OpenMP completion. Single-GPU event time covers a resident kernel. The resident host makespan includes dispatch through completion. Transfer-inclusive operation includes H2D, kernel and D2H. Maximum/per-device event intervals have no aggregate throughput or collaborative scaling ratio. Each timing scope is a separate observation; subtracting times from separate executions does not measure transfer time.

CPU speedup divides serial compute by OpenMP compute. GPU offload speedup divides serial compute by transfer-inclusive operation. Basic/tiled event speedup uses matched single-GPU event scope. Multi-device scaling requires matched resident host makespans from one session and active device identities. Different sessions cannot establish that scaling.

## Summary values

| Variant | N | Threads / active devices | Scope | Trials | Median ms | IQR ms | GFLOPS | Speedup | Baseline |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| cuda-basic | 256 | 1 | gpu_device0_interval | 5 | 0.150144 | 0.000544012 |  |  |  |
| cuda-basic | 256 | 1 | gpu_kernel | 5 | 0.150144 | 0.000544012 | 223.482 |  |  |
| cuda-basic | 256 | 1 | gpu_resident_makespan | 5 | 0.158046 | 0.000627 | 212.308 |  |  |
| cuda-basic | 256 | 1 | gpu_transfer_inclusive | 5 | 0.383983 | 0.024863 | 87.3852 | 69.0647 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 256 | 2 | gpu_device0_interval | 5 | 0.04496 | 0.001344 |  |  |  |
| cuda-multi | 256 | 2 | gpu_device1_interval | 5 | 0.060032 | 0.000992 |  |  |  |
| cuda-multi | 256 | 2 | gpu_max_device_interval | 5 | 0.060032 | 0.000992 |  |  |  |
| cuda-multi | 256 | 2 | gpu_resident_makespan | 5 | 0.117475 | 0.00871 | 285.63 | 0.633684 | cuda-tiled_1gpu_resident_makespan |
| cuda-multi | 256 | 2 | gpu_transfer_inclusive | 5 | 0.282409 | 0.019837 | 118.815 | 93.9052 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 256 | 1 | gpu_device0_interval | 5 | 0.06672 | 3.20002e-05 |  |  |  |
| cuda-tiled | 256 | 1 | gpu_kernel | 5 | 0.06672 | 3.20002e-05 | 502.914 | 2.25036 | cuda-basic_gpu_kernel |
| cuda-tiled | 256 | 1 | gpu_resident_makespan | 5 | 0.074442 | 0.000385 | 450.746 |  |  |
| cuda-tiled | 256 | 1 | gpu_transfer_inclusive | 5 | 0.300093 | 0.009273 | 111.813 | 88.3715 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 256 | 1 | cpu_compute | 5 | 23.5625 | 2.12531 | 1.42406 | 1.1255 | serial_cpu_compute |
| omp | 256 | 2 | cpu_compute | 5 | 21.5047 | 7.33491 | 1.56033 | 1.2332 | serial_cpu_compute |
| omp | 256 | 4 | cpu_compute | 5 | 17.6302 | 2.45754 | 1.90323 | 1.50422 | serial_cpu_compute |
| serial | 256 | 1 | cpu_compute | 5 | 26.5197 | 10.6387 | 1.26527 | 1 | serial_cpu_compute |
| cuda-basic | 512 | 1 | gpu_device0_interval | 5 | 0.87632 | 0.00185603 |  |  |  |
| cuda-basic | 512 | 1 | gpu_kernel | 5 | 0.87632 | 0.00185603 | 306.321 |  |  |
| cuda-basic | 512 | 1 | gpu_resident_makespan | 5 | 0.886494 | 0.003028 | 302.806 |  |  |
| cuda-basic | 512 | 1 | gpu_transfer_inclusive | 5 | 1.74643 | 0.024992 | 153.705 | 134.017 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 512 | 2 | gpu_device0_interval | 5 | 0.326944 | 0.000640005 |  |  |  |
| cuda-multi | 512 | 2 | gpu_device1_interval | 5 | 0.392416 | 0.00217599 |  |  |  |
| cuda-multi | 512 | 2 | gpu_max_device_interval | 5 | 0.392416 | 0.00217599 |  |  |  |
| cuda-multi | 512 | 2 | gpu_resident_makespan | 5 | 0.482647 | 0.00047 | 556.173 | 1.22321 | cuda-tiled_1gpu_resident_makespan |
| cuda-multi | 512 | 2 | gpu_transfer_inclusive | 5 | 1.05177 | 0.025434 | 255.222 | 222.53 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 512 | 1 | gpu_device0_interval | 5 | 0.580992 | 0.00214398 |  |  |  |
| cuda-tiled | 512 | 1 | gpu_kernel | 5 | 0.580992 | 0.00214398 | 462.03 | 1.50832 | cuda-basic_gpu_kernel |
| cuda-tiled | 512 | 1 | gpu_resident_makespan | 5 | 0.590381 | 0.002187 | 454.682 |  |  |
| cuda-tiled | 512 | 1 | gpu_transfer_inclusive | 5 | 1.45628 | 0.017748 | 184.33 | 160.719 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 512 | 1 | cpu_compute | 5 | 224.014 | 5.85224 | 1.1983 | 1.04481 | serial_cpu_compute |
| omp | 512 | 2 | cpu_compute | 5 | 99.4264 | 1.2329 | 2.69984 | 2.35401 | serial_cpu_compute |
| omp | 512 | 4 | cpu_compute | 5 | 84.9506 | 1.92402 | 3.1599 | 2.75514 | serial_cpu_compute |
| serial | 512 | 1 | cpu_compute | 5 | 234.051 | 6.71633 | 1.14691 | 1 | serial_cpu_compute |
| cuda-basic | 1024 | 1 | gpu_device0_interval | 5 | 6.35165 | 0.00355196 |  |  |  |
| cuda-basic | 1024 | 1 | gpu_kernel | 5 | 6.35165 | 0.00355196 | 338.099 |  |  |
| cuda-basic | 1024 | 1 | gpu_resident_makespan | 5 | 6.36296 | 0.005495 | 337.498 |  |  |
| cuda-basic | 1024 | 1 | gpu_transfer_inclusive | 5 | 9.06797 | 0.040293 | 236.821 | 338.272 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 1024 | 2 | gpu_device0_interval | 5 | 1.99728 | 0.00348794 |  |  |  |
| cuda-multi | 1024 | 2 | gpu_device1_interval | 5 | 2.07027 | 0.00518417 |  |  |  |
| cuda-multi | 1024 | 2 | gpu_max_device_interval | 5 | 2.07027 | 0.00518417 |  |  |  |
| cuda-multi | 1024 | 2 | gpu_resident_makespan | 5 | 2.14389 | 0.007731 | 1001.67 | 1.84032 | cuda-tiled_1gpu_resident_makespan |
| cuda-multi | 1024 | 2 | gpu_transfer_inclusive | 5 | 4.03467 | 0.026515 | 532.258 | 760.27 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 1024 | 1 | gpu_device0_interval | 5 | 3.93386 | 0.00127983 |  |  |  |
| cuda-tiled | 1024 | 1 | gpu_kernel | 5 | 3.93386 | 0.00127983 | 545.898 | 1.61461 | cuda-basic_gpu_kernel |
| cuda-tiled | 1024 | 1 | gpu_resident_makespan | 5 | 3.94546 | 0.001753 | 544.292 |  |  |
| cuda-tiled | 1024 | 1 | gpu_transfer_inclusive | 5 | 6.54064 | 0.019243 | 328.329 | 468.981 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 1024 | 1 | cpu_compute | 5 | 3072.79 | 7.06572 | 0.69887 | 0.998256 | serial_cpu_compute |
| omp | 1024 | 2 | cpu_compute | 5 | 1288.9 | 2.72347 | 1.66613 | 2.37988 | serial_cpu_compute |
| omp | 1024 | 4 | cpu_compute | 5 | 4583.02 | 91.4045 | 0.468574 | 0.669304 | serial_cpu_compute |
| serial | 1024 | 1 | cpu_compute | 5 | 3067.44 | 103.654 | 0.700091 | 1 | serial_cpu_compute |
| cuda-basic | 2048 | 1 | gpu_device0_interval | 5 | 31.7056 | 0.386305 |  |  |  |
| cuda-basic | 2048 | 1 | gpu_kernel | 5 | 31.7056 | 0.386305 | 541.857 |  |  |
| cuda-basic | 2048 | 1 | gpu_resident_makespan | 5 | 31.7196 | 0.385052 | 541.617 |  |  |
| cuda-basic | 2048 | 1 | gpu_transfer_inclusive | 5 | 46.0531 | 2.33737 | 373.044 | 1492.42 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-multi | 2048 | 2 | gpu_device0_interval | 5 | 8.92314 | 0.0562239 |  |  |  |
| cuda-multi | 2048 | 2 | gpu_device1_interval | 5 | 22.2149 | 7.25709 |  |  |  |
| cuda-multi | 2048 | 2 | gpu_max_device_interval | 5 | 22.2149 | 7.25709 |  |  |  |
| cuda-multi | 2048 | 2 | gpu_resident_makespan | 5 | 22.3397 | 7.32956 | 769.029 | 0.845483 | cuda-tiled_1gpu_resident_makespan |
| cuda-multi | 2048 | 2 | gpu_transfer_inclusive | 5 | 29.7531 | 7.28186 | 577.415 | 2310.04 | serial_cpu_compute / gpu_transfer_inclusive |
| cuda-tiled | 2048 | 1 | gpu_device0_interval | 5 | 18.8749 | 0.444609 |  |  |  |
| cuda-tiled | 2048 | 1 | gpu_kernel | 5 | 18.8749 | 0.444609 | 910.196 | 1.67977 | cuda-basic_gpu_kernel |
| cuda-tiled | 2048 | 1 | gpu_resident_makespan | 5 | 18.8878 | 0.429701 | 909.573 |  |  |
| cuda-tiled | 2048 | 1 | gpu_transfer_inclusive | 5 | 30.8381 | 2.33057 | 557.099 | 2228.76 | serial_cpu_compute / gpu_transfer_inclusive |
| omp | 2048 | 1 | cpu_compute | 5 | 82363 | 297.752 | 0.208587 | 0.834485 | serial_cpu_compute |
| omp | 2048 | 2 | cpu_compute | 5 | 42641.3 | 479.728 | 0.402892 | 1.61183 | serial_cpu_compute |
| omp | 2048 | 4 | cpu_compute | 5 | 41244.2 | 502.561 | 0.41654 | 1.66643 | serial_cpu_compute |
| serial | 2048 | 1 | cpu_compute | 5 | 68730.7 | 26.6213 | 0.249959 | 1 | serial_cpu_compute |

## Profiler evidence and interpretation

Recorded tool outcomes are listed below. A completed process alone does not establish complete or matching device evidence.

| Tool | Recorded status | Runs |
| --- | --- | ---: |
| application_preflight | completed | 3 |
| ncu | permission_denied | 3 |
| nsys | completed | 3 |

An arithmetic-intensity load model is not measured DRAM traffic. A DRAM roof needs matching device-specific peak sources. For the previously quoted 8100 GFLOP/s and 300 GB/s, the ridge is **27 FLOP/B**; a modeled intensity near 4 lies below that ridge. Cache, PCIe topology and bandwidth explanations remain hypotheses without matching counters or traces. Basic CUDA accesses neighboring B columns across neighboring threads, so a blanket globally-uncoalesced explanation is unsupported.

## Reproduction and acceptance

Retrieve or run a clean pinned source revision on the selected GPU host. Save the complete source/config/binary identities, raw CSV, independent validation, command logs, actual device allocation and separate tool captures. Run all comparison baselines in the same session, repeat the campaign, then regenerate this report from the accepted raw CSV. Do not substitute the 29 October WSL/laptop campaign for these reported Kaggle campaigns.

Generate a new report with:

```bash
python scripts/report_results.py --input RUN/core/benchmark/benchmark.csv --metadata RUN/core/benchmark/metadata.json --profile-dir RUN/profiles --output RUN/report.md
python scripts/archive_results.py --run-dir RUN --label reviewed-campaign --evidence-root evidence
```

Optional multi-GPU work must first pass boundary/failure handling and explicit multi-device profiling acceptance. A core-only build/report remains a valid four-version route under the current working scope.
