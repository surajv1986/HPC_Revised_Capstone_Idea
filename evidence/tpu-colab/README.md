# Colab TPU v5 lite Empirical Evidence (`hpc-run-20261128T134829Z-e715a3eb`)

| Artifact | Description |
| --- | --- |
| [CPU_vs_TPU_REPORT.md](CPU_vs_TPU_REPORT.md) | Markdown summary table comparing `serial-ijk`, `serial-ikj`, `serial-block32`, `omp-ikj` (4 & 24 threads), `tpu-single-e2e-offload`, `tpu-single-resident-fp32`, and `tpu-single-resident-bf16` ($N = 256 \dots 4096$). |
| [combined_cpu_tpu_summary.csv](combined_cpu_tpu_summary.csv) | Unified CPU + TPU summary CSV with medians, IQRs, GFLOPS, speedup vs `serial-ijk`, and speedup vs fastest CPU. |
| [tpu_summary.csv](tpu_summary.csv) & [tpu_trials.csv](tpu_trials.csv) | TPU `TPU v5 lite` (`jax 0.11.2`) aggregated medians and raw trial timings + NumPy FP64 error bounds. |
| [cache_latency_probe.csv](cache_latency_probe.csv) | Pointer-chasing latency measurements across L1/L2/L3/DRAM on the 24-vCPU Colab host. |
| [env_info.json](env_info.json), [source_identity.json](source_identity.json), [source_manifest.json](source_manifest.json) | Hardware/toolchain provenance and SHA256-verified source manifest. |
| [cpu-evidence/](cpu-evidence/) | Audited CPU locality campaign (`summary.csv`, `benchmark.csv`, `per_thread.csv`, `independent_validation.json`, `inventory.json`, `SHA256.json`). |
| [plots/](plots/) | 7 PNG visualizations (`01`–`03`, `05`–`08`) comparing CPU optimization progression, runtime scaling, throughput, Amdahl offload overhead, FP64 error, and cache latency. |

*(Raw `.f32` matrix binary dumps from `cpu-raw/` are excluded from Git tracking; every other evidence artifact is retained.)*
