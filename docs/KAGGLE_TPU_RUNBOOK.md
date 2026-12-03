# Kaggle TPU Runbook: CPU (`ijk`, `ikj`, `blocked`, `OpenMP`) vs Google Cloud TPU (v5e-8 / v3-8)

Use **[Kaggle_HPC_CPU_vs_TPU.ipynb](../notebooks/Kaggle_HPC_CPU_vs_TPU.ipynb)** when running on a **Kaggle TPU session** (`TPU v5e-8` or `TPU VM v3-8`) with **no GPU hardware**.

> [!NOTE]
> Because a Kaggle TPU VM has **no NVIDIA GPU / CUDA driver / `nvcc`**, this runbook compiles the C++17 CPU & OpenMP targets cleanly with `-DMATMUL_ENABLE_CUDA=OFF -DMATMUL_ENABLE_CPU_LOCALITY=ON` and compares every CPU optimization tier against real **Cloud TPU Matrix Multiply Unit (MXU)** execution via JAX/XLA. No GPU-specific benchmarks are executed in this session.

---

## 1. Two-Tier Benchmark Design (Parity + Peak Saturation)

### Tier A — Apples-to-Apples CPU vs TPU Parity ($N = 256, 512, 1024, 2048, 4096$)
All variants execute on identical `A.f32` / `B.f32` inputs and validate against NumPy FP64 BLAS:

| Category | Variant ID | What It Measures |
| :--- | :--- | :--- |
| **CPU L0 (Baseline)** | `serial-ijk` | Naive triple-loop baseline (stride-$N$ misses on Matrix $B$). |
| **CPU L1 (Locality)** | `serial-ikj` | Loop interchange (stride-1 spatial locality + auto-vectorization). |
| **CPU L2 (Cache Tiling)** | `serial-blocked` | 2D cache tiling / blocking ($B \in \{32, 64, 128\}$) to keep tiles in L1/L2 cache. |
| **CPU L3 (Naive OMP)** | `omp-ijk` | Multithreaded OpenMP on stride-$N$ access (memory bus saturation trap). |
| **CPU L3 (Tiled OMP)** | `omp-blocked` | OpenMP + 2D cache tiling across thread counts. |
| **CPU L3 (Fastest CPU)** | `omp-ikj` | OpenMP + stride-1 loop interchange across thread counts (`1..16`). |
| **CPU Probe** | `cache_latency_probe` | Pointer-chasing latency curve across L1, L2, L3, and DRAM on Kaggle's host CPU. |
| **TPU L4 (Amdahl)** | `tpu-single-e2e-offload` | Host NumPy ➔ TPU HBM ➔ Matmul ➔ Host NumPy readback (transfer + compute overhead). |
| **TPU L5 (Strict FP32)** | `tpu-single-resident-fp32` | 1 TPU chip resident compute with `jax.lax.Precision.HIGHEST`. |
| **TPU L6 (MXU Default)** | `tpu-single-resident-mxu` | 1 TPU chip default MXU mode (`float32` buffers). |
| **TPU L6 (Native BF16)** | `tpu-single-resident-bf16` | 1 TPU chip native `jnp.bfloat16` in HBM. |
| **TPU L7 (Multi-Chip)** | `tpu-multi-resident-1d` | Row-sharded $A$ and replicated $B$ across all 8 TPU chips. |

### Tier B — TPU v5e-8 Peak Hardware Saturation ($N = 4096, 8192, 16384$)
Small matrices ($N \le 2048$) finish on TPU v5e-8 in microseconds and become **host-dispatch-bound**. Tier B pushes **TPU v5e-8** toward its theoretical ceiling (~197 TFLOPS BF16/chip, ~1,576 TFLOPS aggregate):
- Allocates matrices directly inside TPU HBM (zero host copy overhead).
- Uses **`jax.lax.fori_loop` + `jax.lax.optimization_barrier`** to amortize Python dispatch and prevent XLA loop-invariant hoisting.
- Benchmarks **`1-Chip`**, **`8-Chip 1D Row`**, and **`8-Chip 2D Torus (4×2)`** sharding in both native `bfloat16` and `float32`.

*(Why no `cuda-basic` / `cuda-tiled` here? CUDA kernels require NVIDIA hardware. On TPU, hardware matrix tiling happens natively inside the XLA-compiled 128×128 Systolic Array MXU rather than CUDA shared memory.)*

---

## 2. Step-by-Step Kaggle Setup Instructions

1. **Create Verified Source Package:**
   ```bash
   python3 scripts/package_source.py --force
   ```
   Writes `artifacts/hpc_source.zip` including the notebook and all C++/Python sources.
2. **Import Notebook to Kaggle:**
   - Open [Kaggle](https://www.kaggle.com/) ➔ **Create** ➔ **New Notebook** ➔ **File** ➔ **Import Notebook** ➔ upload `notebooks/Kaggle_HPC_CPU_vs_TPU.ipynb`.
3. **Select Accelerator:**
   - In **Notebook Settings** ➔ **Accelerator**, select **`TPU v5e-8`** (or **`TPU VM v3-8`**).
4. **Attach Source Input:**
   - **Add Input** ➔ **Upload** ➔ select `artifacts/hpc_source.zip`.
5. **Run All Cells:**
   - Generates `combined_cpu_tpu_summary.csv`, `tpu_v5e_peak_summary.csv`, `CPU_vs_TPU_REPORT.md`, 8 PNG charts, and a downloadable `hpc-tpu-run-<id>.zip`.

---

## Running on Google Colab TPU (Alternative to Kaggle Queue)

If Kaggle's TPU queue is backed up, the exact same notebook works out-of-the-box on **Google Colab** (`v5e-1 TPU` or `TPU v2-8`):

1. **No external dataset is needed** — matrices are generated deterministically inside the benchmark (`seed = 42`). You only need `artifacts/hpc_source.zip`.
2. Open [Google Colab](https://colab.research.google.com/) ➔ **Upload notebook** ➔ select `notebooks/Kaggle_HPC_CPU_vs_TPU.ipynb`.
3. Select **Runtime** ➔ **Change runtime type** ➔ **`v5e-1 TPU`** (or **`TPU v2-8`**).
4. Click **Runtime** ➔ **Run all**. The first code cell automatically detects Colab, installs `cmake`/`libomp-dev` if needed, and prompts you to upload `artifacts/hpc_source.zip`.

---

## 3. Generated Charts Included in the Notebook

1. **`01_methodology_progression_bars.png`** — Clean side-by-side optimization-level bar charts (`L0 Naive i-j-k` $\rightarrow$ `L1 ikj` $\rightarrow$ `L2 Tiled` $\rightarrow$ `L3 OpenMP` $\rightarrow$ `L4-L7 TPU`) at $N=1024$ and $N=2048$.
2. **`02_cpu_vs_tpu_runtime_log.png`** — Median runtime (ms, log scale) from $N=256$ to $4096$.
3. **`03_cpu_vs_tpu_gflops_and_tflops.png`** — Throughput curve (GFLOPS, log scale) spanning all the way from CPU ($N=256$) up to TPU v5e-8 Peak Saturation ($N=16384$).
4. **`04_tpu_v5e8_peak_saturation.png`** — TPU v5e-8 TFLOPS breakdown (1-Chip vs 8-Chip 1D vs 8-Chip 2D Torus `4×2` vs Sustained Loop) and Multi-Chip Strong Scaling efficiency.
5. **`05_cpu_locality_and_omp_scaling.png`** — OpenMP thread scaling (`ijk` vs `ikj` vs `blocked`) + 2D cache block size sensitivity ($B=32, 64, 128$).
6. **`06_tpu_amdahl_offload_vs_compute.png`** — TPU resident compute vs end-to-end host-to-TPU transfer overhead (**Amdahl's Law**).
7. **`07_numerical_accuracy_fp64.png`** — Relative Frobenius error comparison vs NumPy FP64 across CPU FP32, TPU FP32 Highest, TPU MXU Default, and TPU Native BF16.
8. **`08_cpu_cache_latency_probe.png`** — Empirical L1/L2/L3/DRAM latency curve on the Kaggle VM host CPU.
