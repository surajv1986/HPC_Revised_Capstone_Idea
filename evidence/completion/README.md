# Completion branch verification

The three test environments below built source commit `ef6bcbc473fb665d7b9e4de79da561a6803917d9` from the same 56-file source manifest. The source ZIP SHA256 was `413dc58ecf086c4abcb87c088304c32674acff519fb6ee14b33a36e438d6fd06`. The package identified its source as clean. Each campaign records its own binary digest and hardware.

| Environment | Build and correctness | Pilot |
| --- | --- | --- |
| Windows CPU | 20 CTests, 39 Python tests and 18 independent NumPy checks passed | 12 configurations and 36 trials |
| WSL, GeForce RTX 3050 Ti | 24 CTests passed, one physical two-device test skipped, 36 independent NumPy checks passed | 18 configurations and 54 trials |
| Kaggle, two Tesla T4s and four permitted CPUs | All 25 CTests, 39 Python tests and 45 independent NumPy checks passed | 21 configurations and 63 trials |

Ten CTests use a host-side test double to force resident corruption, operation corruption and worker failures. The separate physical two-device CTest passed on Kaggle. The N=1 case recorded two requested GPUs, one active partition and passing checks for both executions. [Two-device CTest log](kaggle-2t4/build/logs/ctest.stdout.txt) Â· [N=1 partition metadata](kaggle-2t4/validate/checks/runs/random-n1-cuda-multi/metadata.json) Â· [N=1 numerical validation](kaggle-2t4/validate/checks/runs/random-n1-cuda-multi/validation.json)

All 21 applicable Compute Sanitizer checks completed on Kaggle. Nsight Systems accepted the basic, tiled and collaborative traces. At N=256 the two-device operation trace contains one selected kernel, two host-to-device copies and one device-to-host copy on each T4. The kernel intervals in that trace did not overlap. Nsight Compute reported insufficient hardware-counter permissions, so the roofline analysis has no measured DRAM intensity from this capture. [Profiler outcomes](kaggle-2t4/profiles/profile_summary.json) Â· [Capture files](kaggle-2t4/acceptance_captures.zip)

The private acceptance notebook retains the full job output. The download record provides SHA256 hashes for the complete evidence ZIP, capture ZIP and acceptance summary. The tracked files here are selected original records from those downloads. [Private Kaggle acceptance run](https://www.kaggle.com/code/surajviyer/hpc-private-2t4-acceptance-20261113-v1) Â· [Download checksums](kaggle-2t4/acceptance_downloads.json)

## Five-repeat Kaggle core benchmark

This separate two-T4 session built the same source package and passed 45 independent checks. It ran serial, OpenMP with 1, 2 and 4 threads, and all three CUDA variants at N=256, 512, 1024 and 2048. Each configuration used one warm-up and five measured trials. The 140 raw rows cover 28 configurations. Numerical records for each configuration are available alongside the raw data. [Generated core report](kaggle-core/report/core_report.md) · [Raw trials](kaggle-core/core/benchmark/benchmark.csv) · [Configuration checks](kaggle-core/per_configuration_validation.json)

At N=2048, the one-device tiled resident host makespan was 18.888 ms and the two-device makespan was 22.340 ms (median ratio 0.85×). Transfer-inclusive medians were 30.838 and 29.753 ms respectively (ratio 1.04×). These comparisons use baselines from this session. The CSV includes quartiles, IQR and the applicable timing scope for each figure. [Summary statistics](kaggle-core/core/benchmark/plots/summary.csv)

The roofline output labels modeled traffic separately from measured counters. See the profiler summary for this session’s outcomes. [Roofline manifest](kaggle-core/report/roofline/roofline_manifest.json) · [Private Kaggle core notebook](https://www.kaggle.com/code/surajviyer/hpc-private-two-t4-frozen-core-20261113)

Run the following commands from the repository root to rebuild the pilot summary and report from the committed records. Choose a writable output directory.

```bash
B=evidence/completion/kaggle-2t4/pilot/benchmark
python scripts/plot_results.py --input "$B/benchmark.csv" --output-dir results/rebuilt-pilot
python scripts/report_results.py --input "$B/benchmark.csv" --metadata "$B/metadata.json" --output results/rebuilt-pilot/report.md
```
