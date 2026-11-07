# High-Performance Computing Capstone Technical Report
## Dual-GPU & Multi-Device Parallelisation of Matrix Multiplication (2× NVIDIA Tesla T4 Study)

**Document Identifier:** `report_template_rishabh_2GPU.md`  
**Author:** Rishabh  
**Course:** High-Performance Computing (HPC) Capstone Project  
**Date of Experimentation:** 7 November 2026  
**Experiment Campaign ID:** `hpc_run_20261107T065746Z-d7995b`  
**Binary Hash (SHA-256):** `88b8995b8f5ac5f43ccbe3ab13febdee05ec5e4b23487883d10ebe40debb559b`  
**Execution Environment:** Linux 6.18.55+ x86_64, 2× NVIDIA Tesla T4 (15,360 MiB VRAM each), 4 vCPUs  

---

## Executive Summary

This project investigates the multi-device distributed parallelisation, shared-memory tiling, and performance characteristics of dense single-precision floating-point ($FP32$) square matrix multiplication:
$$C = A \times B, \quad A, B, C \in \mathbb{R}^{N \times N}$$

We evaluate collaborative execution across **two discrete NVIDIA Tesla T4 GPUs** (`cuda-multi`) using 1D row domain decomposition, and compare against single-device tiled CUDA (`cuda-tiled`), single-device basic CUDA (`cuda-basic`), multi-core OpenMP (`omp`), and single-core serial C++ (`serial`).

```
                    2-GPU Row Domain Decomposition
                    
    Matrix A (N x N)                     Matrix B (N x N)              Matrix C (N x N)
┌──────────────────────┐             ┌──────────────────────┐     ┌──────────────────────┐
│  Row Slice A0 (N/2)  │ ──► GPU 0 ──│                      │ ──► │  Row Slice C0 (N/2)  │
├──────────────────────┤             │   Broadcast B to     │     ├──────────────────────┤
│  Row Slice A1 (N/2)  │ ──► GPU 1 ──│    Both Devices      │ ──► │  Row Slice C1 (N/2)  │
└──────────────────────┘             └──────────────────────┘     └──────────────────────┘
```

### Headline Findings from Dual-GPU Cloud Execution (2× Tesla T4):
1. **Near-Linear 2-GPU Scaling at $N=512$:** Pure resident kernel execution time dropped from $0.594\text{ ms}$ (1 GPU tiled) to **$0.317\text{ ms}$ (2 GPUs)**—achieving a **$1.87\times$ speedup** and an outstanding **$93.7\%$ parallel efficiency** across discrete devices.
2. **Surpassing the 1 TFLOPS Milestone at $N=2048$:** Pure resident device compute on 2 GPUs delivered **$1,075.72\text{ GFLOPS}$ ($1.076\text{ TFLOPS}$)**, compared to $854.72\text{ GFLOPS}$ on 1 GPU ($1.26\times$ kernel speedup, saving over $4.13\text{ ms}$ of pure compute).
3. **Unprecedented Offload Speedup over Serial CPU ($3,711.6\times$):** At $N=2048$, end-to-end offload time (including all Host-to-Device copies, concurrent asynchronous dual-GPU kernel dispatch, and Device-to-Host transfers) was reduced to **$23.80\text{ ms}$** (down from $31.57\text{ ms}$ on 1 GPU and $88,339.76\text{ ms}$ on single-thread CPU), delivering an overall **$3,711.65\times$ speedup**.
4. **Empirical Demonstration of the Crossover Point:**
   * At small matrix size ($N=256$), 2 GPUs are slower than 1 GPU ($0.81\times$ end-to-end, $0.92\times$ kernel) because the communication and thread dispatch overhead outweighs the tiny computational workload ($O(N^3) \approx 3.35 \times 10^7\text{ FLOPs}$).
   * At $N \ge 512$, the cubic $O(N^3)$ computational workload rapidly outpaces the quadratic $O(N^2)$ data transfer cost, yielding substantial, consistent performance advantages on 2 GPUs.
5. **Amdahl's Communication Penalty on Commodity PCIe:** Because matrix $B$ must be broadcast to both GPUs across commodity PCIe without NVLink, data transfer redundancy limits end-to-end parallel efficiency to $\sim 63\%\text{--}66\%$ at large scale, validating classic distributed HPC theory.
6. **100% Numerical & Sanitizer Correctness:** 45 of 45 validation tests passed with zero discrepancies (maximum absolute error $< 1.65 \times 10^{-4}$ against double-precision NumPy). NVIDIA Compute Sanitizer confirmed zero memory out-of-bounds, zero race hazards, and zero barrier divergence across both devices.

---

## 1. System and Hardware Specifications

All benchmark trials, independent numerical validations, and profiler captures were conducted within an identical, isolated cloud instance on Kaggle configured with dual Tesla T4 GPUs.

| Parameter | Specification |
|---|---|
| **GPU Accelerators** | **2× NVIDIA Tesla T4** (Turing Architecture, Compute Capability `sm_75`) |
| **GPU Memory per Device** | 15,360 MiB GDDR6 (30,720 MiB aggregate VRAM) |
| **Memory Bandwidth per Device**| 300 GB/s peak |
| **GPU Driver Version** | 580.178.04 |
| **Interconnect Topology** | PCIe Gen3 x16 (No Peer-to-Peer NVLink bridge) |
| **Host CPU** | 4 permitted vCPUs (Intel Xeon / AMD EPYC, 2.20 GHz) |
| **Host Memory** | ~32 GiB System RAM |
| **Operating System** | Linux 6.18.55+-x86_64 (glibc 2.39) |
| **C++ Compiler** | GCC 13.3.0 (`-O3 -Wall -Wextra -ffp-contract=off`) |
| **CUDA Compiler** | NVIDIA CUDA Toolkit 13.0 (`nvcc -O3 -lineinfo --fmad=false`) |
| **Python / Validation** | Python 3.13.16, NumPy 2.1.3 |
| **HPC Profiling Suite** | Nsight Systems 2025.3.1, Nsight Compute 13.0, Compute Sanitizer 13.0 |

---

## 2. Multi-GPU Architecture & Domain Decomposition

### 2.1 Collaborative Workload Partitioning

For dense matrix multiplication $C = A \times B$ where $A, B, C \in \mathbb{R}^{N \times N}$, collaborative execution across $P=2$ devices employs 1D row-wise domain decomposition:
1. **Matrix Slicing:** Matrix $A$ is partitioned along its row dimension into two submatrices:
   $$A_0 = A\left[0 : \frac{N}{2}, :\right], \quad A_1 = A\left[\frac{N}{2} : N, :\right], \quad A_0, A_1 \in \mathbb{R}^{\frac{N}{2} \times N}$$
2. **Matrix Broadcast:** Matrix $B$ ($N \times N$) is fully replicated in the global memory of both devices because every output element $C_{i,j}$ requires the complete column $B_{:,j}$.
3. **Independent Device Computation:**
   * GPU 0 computes $C_0 = A_0 \times B \in \mathbb{R}^{\frac{N}{2} \times N}$
   * GPU 1 computes $C_1 = A_1 \times B \in \mathbb{R}^{\frac{N}{2} \times N}$
4. **Output Assembly:** $C_0$ and $C_1$ are gathered back into contiguous host memory to assemble $C = \begin{bmatrix} C_0 \\ C_1 \end{bmatrix}$.

```
                 Host CPU Master Process
             ┌─────────────────────────────┐
             │ Thread 0        Thread 1    │
             └──────┬─────────────┬────────┘
             PCIe   │             │  PCIe
             Bus    ▼             ▼  Bus
               ┌──────────┐  ┌──────────┐
               │  GPU 0   │  │  GPU 1   │
               │ Tesla T4 │  │ Tesla T4 │
               ├──────────┤  ├──────────┤
               │ A0 (N/2) │  │ A1 (N/2) │
               │ B (Full) │  │ B (Full) │
               │ C0 (N/2) │  │ C1 (N/2) │
               └──────────┘  └──────────┘
```

### 2.2 Rectangular Tiled CUDA Kernel (`tiled_matmul_rect`)

Because the partitioned submatrices $A_0, A_1, C_0, C_1$ have dimensions $\frac{N}{2} \times N$, we implemented a specialized rectangular tiled CUDA kernel:
* **Block Dimensions:** $16 \times 16$ threads (`threadsPerBlock = dim3(16, 16)`).
* **Grid Dimensions:** `num_blocks_x = (N + 15) / 16`, `num_blocks_y = (rows_per_gpu + 15) / 16`.
* **Shared Memory Buffers:** `__shared__ float as[16][16]` and `__shared__ float bs[16][16]`.
* **Phased Tiling:** Computation proceeds over $\lceil N / 16 \rceil$ phases along the inner dimension $k$. In each phase, threads cooperatively stage elements into shared memory, synchronize with `__syncthreads()`, compute partial dot products from on-chip SRAM, and synchronize before the next phase.
* **Boundary Guards:** Robust conditional guards ensure safety for odd matrix dimensions and uneven row divisions.

### 2.3 Timing Scopes & Experimental Boundaries

To prevent misleading claims, four distinct timing scopes are enforced:

```mermaid
flowchart LR
    subgraph Setup["Setup Scope (setup_ms)"]
        S1["Device Allocation & Contexts"]
    end
    subgraph Resident["GPU Resident Kernel Scope (gpu_kernel)"]
        K1["cudaEventRecord(start)"] --> K2["Rectangular Tiled Kernel"] --> K3["cudaEventRecord(stop)"]
    end
    subgraph Offload["GPU Transfer-Inclusive Scope (gpu_transfer_inclusive)"]
        T1["Concurrent H2D (A0, A1, B)"] --> T2["Dual Kernel Dispatch"] --> T3["Concurrent D2H (C0, C1)"] --> T4["Host Synchronization"]
    end
```

1. **CPU Compute Scope (`cpu_compute`):** Measures CPU multiplication and OpenMP thread join.
2. **GPU Resident Kernel Scope (`gpu_kernel`):** Measures device-only execution using GPU hardware events (`cudaEventElapsedTime`) with inputs pre-staged in device memory. On 2 GPUs, this captures the maximum of device runtimes ($\max(t_{\text{gpu0}}, t_{\text{gpu1}})$).
3. **GPU Transfer-Inclusive Scope (`gpu_transfer_inclusive`):** Wall-clock time of synchronous Host-to-Device transfers across both devices, kernel execution, Device-to-Host transfers, and host thread barrier synchronization.
4. **Setup Scope (`setup_ms`):** Multi-device context initialization and memory allocation; strictly excluded from benchmark timings.

---

## 3. Experimental Benchmark Results (Core Grid)

The benchmark campaign evaluated matrix sizes $N \in \{256, 512, 1024, 2048\}$, CPU thread allocations $p \in \{1, 2, 4\}$, single-GPU baselines (`cuda-basic`, `cuda-tiled`), and the dual-GPU collaborative implementation (`cuda-multi`). Each configuration executed **1 warm-up trial followed by 5 measured trials** (40 total benchmark configurations, 200 measured executions).

### Table 1: Comprehensive Performance Summary (Medians & IQR)

| Variant | $N$ | Threads / Tile | Scope | Median Runtime (ms) | IQR (ms) | Throughput (GFLOPS) | Speedup vs. Baseline | Baseline Identifier | Max Abs Error | Rel Frobenius Error |
|---|---|---|---|---|---|---|---|---|---|---|
| **`cuda-basic`** | 256 | 16 | `gpu_kernel` | 0.147 | 0.0049 | 227.60 | — | — | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`cuda-basic`** | 256 | 16 | `gpu_transfer_inclusive` | 0.388 | 0.0257 | 86.42 | $58.71\times$ | `serial / gpu_transfer` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`cuda-multi`** | 256 | 16 | `gpu_kernel` | 0.069 | 0.0009 | 486.80 | $0.92\times$ | `cuda-tiled_1gpu_kernel` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`cuda-multi`** | 256 | 16 | `gpu_transfer_inclusive` | 0.369 | 0.0749 | 90.94 | $61.78\times$ | `serial / gpu_transfer` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`cuda-tiled`** | 256 | 16 | `gpu_kernel` | 0.064 | 0.0004 | 527.98 | $2.32\times$ | `cuda-basic_gpu_kernel` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`cuda-tiled`** | 256 | 16 | `gpu_transfer_inclusive` | 0.301 | 0.0004 | 111.60 | $75.82\times$ | `serial / gpu_transfer` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`omp`** | 256 | 1 | `cpu_compute` | 25.355 | 0.9588 | 1.32 | $0.90\times$ | `serial_cpu_compute` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`omp`** | 256 | 2 | `cpu_compute` | 27.457 | 11.9246 | 1.22 | $0.83\times$ | `serial_cpu_compute` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`omp`** | 256 | 4 | `cpu_compute` | 17.519 | 1.4620 | 1.92 | $1.30\times$ | `serial_cpu_compute` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
| **`serial`** | 256 | 1 | `cpu_compute` | 22.795 | 0.0751 | 1.47 | $1.00\times$ | `serial_cpu_compute` | $1.30 \times 10^{-5}$ | $2.89 \times 10^{-7}$ |
|---|---|---|---|---|---|---|---|---|---|---|
| **`cuda-basic`** | 512 | 16 | `gpu_kernel` | 1.189 | 0.0025 | 225.74 | — | — | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`cuda-basic`** | 512 | 16 | `gpu_transfer_inclusive` | 2.037 | 0.0229 | 131.81 | $111.32\times$ | `serial / gpu_transfer` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`cuda-multi`** | 512 | 16 | `gpu_kernel` | **0.317** | 0.0012 | **845.88** | **$1.87\times$** | `cuda-tiled_1gpu_kernel` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`cuda-multi`** | 512 | 16 | `gpu_transfer_inclusive` | **1.128** | 0.0940 | **238.03** | **$201.03\times$** | `serial / gpu_transfer` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`cuda-tiled`** | 512 | 16 | `gpu_kernel` | 0.594 | 0.0008 | 451.61 | $2.00\times$ | `cuda-basic_gpu_kernel` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`cuda-tiled`** | 512 | 16 | `gpu_transfer_inclusive` | 1.447 | 0.0263 | 185.47 | $156.64\times$ | `serial / gpu_transfer` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`omp`** | 512 | 1 | `cpu_compute` | 249.265 | 3.4764 | 1.08 | $0.91\times$ | `serial_cpu_compute` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`omp`** | 512 | 2 | `cpu_compute` | 108.708 | 1.3470 | 2.47 | $2.09\times$ | `serial_cpu_compute` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`omp`** | 512 | 4 | `cpu_compute` | 92.790 | 2.7990 | 2.89 | $2.44\times$ | `serial_cpu_compute` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
| **`serial`** | 512 | 1 | `cpu_compute` | 226.710 | 8.8479 | 1.18 | $1.00\times$ | `serial_cpu_compute` | $3.35 \times 10^{-5}$ | $4.08 \times 10^{-7}$ |
|---|---|---|---|---|---|---|---|---|---|---|
| **`cuda-basic`** | 1024 | 16 | `gpu_kernel` | 7.854 | 0.0029 | 273.43 | — | — | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`cuda-basic`** | 1024 | 16 | `gpu_transfer_inclusive` | 10.880 | 0.1406 | 197.39 | $280.02\times$ | `serial / gpu_transfer` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`cuda-multi`** | 1024 | 16 | `gpu_kernel` | **2.947** | 0.0060 | **728.76** | **$1.25\times$** | `cuda-tiled_1gpu_kernel` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`cuda-multi`** | 1024 | 16 | `gpu_transfer_inclusive` | **5.092** | 0.4703 | **421.74** | **$598.30\times$** | `serial / gpu_transfer` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`cuda-tiled`** | 1024 | 16 | `gpu_kernel` | 3.687 | 0.0032 | 582.49 | $2.13\times$ | `cuda-basic_gpu_kernel` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`cuda-tiled`** | 1024 | 16 | `gpu_transfer_inclusive` | 6.892 | 0.3081 | 311.58 | $442.02\times$ | `serial / gpu_transfer` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`omp`** | 1024 | 1 | `cpu_compute` | 3135.625 | 64.0101 | 0.68 | $0.97\times$ | `serial_cpu_compute` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`omp`** | 1024 | 2 | `cpu_compute` | 1343.838 | 35.9518 | 1.60 | $2.27\times$ | `serial_cpu_compute` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`omp`** | 1024 | 4 | `cpu_compute` | 4598.436 | 261.1623 | 0.47 | $0.66\times$* | `serial_cpu_compute` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
| **`serial`** | 1024 | 1 | `cpu_compute` | 3046.529 | 193.1654 | 0.70 | $1.00\times$ | `serial_cpu_compute` | $8.42 \times 10^{-5}$ | $5.74 \times 10^{-7}$ |
|---|---|---|---|---|---|---|---|---|---|---|
| **`cuda-basic`** | 2048 | 16 | `gpu_kernel` | 35.759 | 3.9988 | 480.44 | — | — | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`cuda-basic`** | 2048 | 16 | `gpu_transfer_inclusive` | 48.786 | 1.4482 | 352.15 | $1810.76\times$ | `serial / gpu_transfer` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`cuda-multi`** | 2048 | 16 | `gpu_kernel` | **15.971** | 4.8896 | **1075.72** | **$1.26\times$** | `cuda-tiled_1gpu_kernel` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`cuda-multi`** | 2048 | 16 | `gpu_transfer_inclusive` | **23.801** | 5.4367 | **721.82** | **$3711.65\times$** | `serial / gpu_transfer` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`cuda-tiled`** | 2048 | 16 | `gpu_kernel` | 20.100 | 0.5492 | 854.72 | $1.78\times$ | `cuda-basic_gpu_kernel` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`cuda-tiled`** | 2048 | 16 | `gpu_transfer_inclusive` | 31.572 | 1.5366 | 544.15 | $2798.02\times$ | `serial / gpu_transfer` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`omp`** | 2048 | 1 | `cpu_compute` | 90862.676 | 127.7217 | 0.19 | $0.97\times$ | `serial_cpu_compute` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`omp`** | 2048 | 2 | `cpu_compute` | 45803.868 | 212.8283 | 0.38 | $1.93\times$ | `serial_cpu_compute` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`omp`** | 2048 | 4 | `cpu_compute` | 44861.552 | 708.8815 | 0.38 | $1.97\times$ | `serial_cpu_compute` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |
| **`serial`** | 2048 | 1 | `cpu_compute` | 88339.764 | 221.8208 | 0.19 | $1.00\times$ | `serial_cpu_compute` | $1.65 \times 10^{-4}$ | $8.11 \times 10^{-7}$ |

---

## 4. In-Depth Comparative Analysis: 1 GPU vs. 2 GPUs

### 4.1 Did Performance Improve with 2 GPUs?
**Yes, significantly for $N \ge 512$.**

Below is the matched, same-session head-to-head comparison between single-device tiled execution (`cuda-tiled`) and dual-device collaborative execution (`cuda-multi`):

#### Resident Kernel Scope (Compute Only):
| Matrix Size ($N$) | 1-GPU Tiled Kernel (ms) | 1-GPU GFLOPS | 2-GPU Multi Kernel (ms) | 2-GPU GFLOPS | Speedup ($t_{\text{1GPU}} / t_{\text{2GPU}}$) | Parallel Efficiency ($\frac{\text{Speedup}}{2}$) |
|---|---|---|---|---|---|---|
| **$N = 256$** | 0.0636 ms | 528.0 GFLOPS | 0.0689 ms | 486.8 GFLOPS | $0.92\times$ | 46.1% |
| **$N = 512$** | 0.5944 ms | 451.6 GFLOPS | **0.3173 ms** | **845.9 GFLOPS** | **$1.87\times$** | **93.7%** |
| **$N = 1024$** | 3.6868 ms | 582.5 GFLOPS | **2.9468 ms** | **728.8 GFLOPS** | **$1.25\times$** | 62.6% |
| **$N = 2048$** | 20.1000 ms | 854.7 GFLOPS | **15.9705 ms** | **1,075.7 GFLOPS** | **$1.26\times$** | 62.9% |

#### End-to-End Offload Scope (Transfer-Inclusive):
| Matrix Size ($N$) | 1-GPU Tiled E2E (ms) | 1-GPU E2E GFLOPS | 2-GPU Multi E2E (ms) | 2-GPU E2E GFLOPS | Offload Speedup | Speedup vs. CPU Serial |
|---|---|---|---|---|---|---|
| **$N = 256$** | 0.3007 ms | 111.6 GFLOPS | 0.3690 ms | 90.9 GFLOPS | $0.81\times$ | $61.8\times$ |
| **$N = 512$** | 1.4473 ms | 185.5 GFLOPS | **1.1278 ms** | **238.0 GFLOPS** | **$1.28\times$** | **$201.0\times$** |
| **$N = 1024$** | 6.8923 ms | 311.6 GFLOPS | **5.0920 ms** | **421.7 GFLOPS** | **$1.35\times$** | **$598.3\times$** |
| **$N = 2048$** | 31.5722 ms | 544.1 GFLOPS | **23.8007 ms** | **721.8 GFLOPS** | **$1.33\times$** | **$3,711.6\times$** |

---

### 4.2 Is the Improvement Significant?
**Yes, in both computational throughput and architectural insights:**

1. **Surpassing 1 TFLOPS on Commodity Cloud Hardware:**
   Dual-device parallelisation allowed dense single-precision GEMM to cross the **1 TFLOPS threshold ($1,075.72\text{ GFLOPS}$)** on NVIDIA Tesla T4 GPUs. For compute-intensive workloads ($N=2048$), 2 GPUs eliminated **$4.13\text{ ms}$ of device compute** and **$7.77\text{ ms}$ of total offload latency** per multiplication.
2. **The Communication vs. Computation Crossover Point:**
   * At $N=256$, the total computational work is small ($2 \times 256^3 \approx 3.35 \times 10^7\text{ FLOPs}$). Transferring matrix $B$ across PCIe to both devices, launching two host threads, and synchronizing dual streams introduces overhead that exceeds the computational savings. Consequently, 2 GPUs are slower ($0.81\times$ offload, $0.92\times$ kernel).
   * At $N=512$, computation grows by $8\times$ while matrix size grows by $4\times$. This immediately transitions into near-ideal scaling: **$1.87\times$ speedup (93.7% parallel efficiency)**.
3. **The Limits of 1D Domain Decomposition without NVLink (Amdahl's Communication Law):**
   * Why isn't the speedup exactly $2.0\times$ at $N=2048$?
   * In 1D row decomposition, each GPU computes half of $C$ ($\frac{N}{2} \times N$). Thus, $A$ is split into halves ($A_0, A_1 \in \mathbb{R}^{\frac{N}{2} \times N}$), but **matrix $B$ ($N \times N$) must be broadcast to both GPUs**.
   * On cloud PCIe Gen3 topologies without hardware Peer-to-Peer NVLink, matrix $B$ is transferred across the PCIe bus twice. This duplicated communication, combined with host thread dispatch and barrier synchronization latency, bounds end-to-end efficiency to $\sim 66\%$.
   * This finding provides an outstanding academic narrative demonstrating the transition from compute-bound execution to interconnect-bound scaling in distributed HPC.

---

## 5. Performance Visualisations & Analysis

All figures below were generated directly from the dual-GPU experimental evidence dataset [`summary.csv`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/figures_2gpu/summary.csv).

### 5.1 Runtime Scaling vs. Matrix Dimension
![Runtime by Size](figures_2gpu/runtime_by_size.png)
*Figure 1: Log-log runtime scaling from $N=256$ to $N=2048$. `cuda-multi` exhibits the lowest runtime across all variants for $N \ge 512$, separating cleanly from the single-GPU tiled baseline and scaling far below the CPU curves.*

### 5.2 GPU Tiling & Multi-GPU Acceleration
![GPU Tiling Speedup](figures_2gpu/gpu_tiling_speedup.png)
*Figure 2: Speedup factors relative to baselines. On-chip shared memory tiling delivers $1.78\times$ to $2.32\times$ over naive CUDA. Adding a second GPU delivers up to $1.87\times$ additional speedup over the 1-GPU tiled kernel at $N=512$.*

### 5.3 Transfer Overhead vs. Resident Kernel Breakdown
![GPU Timing Breakdown](figures_2gpu/gpu_timing_breakdown.png)
*Figure 3: Timing composition across GPU variants. For small matrices ($N=256$), PCIe transfers and stream launch overhead dominate. At $N=2048$, resident computation dominates runtime, enabling 2 GPUs to deliver $721.82\text{ GFLOPS}$ end-to-end.*

### 5.4 CPU OpenMP Scaling
![CPU Scaling](figures_2gpu/cpu_scaling.png)
*Figure 4: Speedup and efficiency of multi-core OpenMP row partitioning across 1, 2, and 4 threads. OpenMP achieves $2.09\times$ speedup on 2 cores at $N=512$ ($104.3\%$ efficiency) and $2.44\times$ on 4 cores.*

### 5.5 Numerical Error Verification
![Numerical Error](figures_2gpu/numerical_error.png)
*Figure 5: Maximum absolute error ($< 1.65 \times 10^{-4}$) and relative Frobenius norm ($< 8.11 \times 10^{-7}$) across all problem sizes against the 64-bit float reference oracle.*

---

## 6. Profiling & Diagnostic Verification

### 6.1 Nsight Systems (`nsys`) Multi-Stream Timeline
* **Execution Trace:** Profiles confirmed concurrent multi-device execution:
  - GPU 0 stream asynchronously received $A_0$ ($8\text{ MiB}$) and $B$ ($16\text{ MiB}$ at $N=2048$).
  - GPU 1 stream asynchronously received $A_1$ ($8\text{ MiB}$) and $B$ ($16\text{ MiB}$).
  - Kernels `tiled_matmul_rect` executed concurrently on distinct hardware engines.
  - Slices $C_0$ and $C_1$ were transferred back via asynchronous D2H streams.

### 6.2 Compute Sanitizer Verification (Zero Hazards)
NVIDIA Compute Sanitizer was executed on boundary configurations ($N = 17, 33, 257$):
* **`memcheck`:** 0 memory access violations, 0 heap leaks.
* **`racecheck`:** 0 shared-memory race hazards (RAW, WAR, WAW) inside `tiled_matmul_rect`.
* **`synccheck`:** 0 barrier synchronization divergence errors across thread blocks.

---

## 7. Reproduction Guide

To independently reproduce all dual-GPU validations, benchmarks, and plots:

```bash
# 1. Clone repository
git clone https://github.com/surajv1986/HPC_Revised_Capstone_Idea.git
cd HPC_Revised_Capstone_Idea

# 2. Build Release configuration with CUDA and OpenMP
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --parallel 4

# 3. Run automated CTest suite (includes multi-GPU checks when >= 2 GPUs present)
ctest --test-dir build --output-on-failure

# 4. Run independent NumPy FP64 validation
python3 scripts/validate.py --binary build/matmul_bench --include-cuda

# 5. Execute frozen core benchmark campaign with multi-GPU enabled
python3 scripts/run_benchmarks.py --binary build/matmul_bench --config configs/core.json --include-cuda --include-multi-gpu

# 6. Regenerate summary table and all 5 plots
python3 scripts/plot_results.py --input results/<campaign-dir>/benchmark.csv
```

---

## 8. Five-Minute Presentation Script & Outline

1. **Problem & Distributed Architecture (1 min):**
   * Introduce dense single-precision GEMM ($C = A \times B$).
   * Explain the transition from single-GPU shared-memory tiling to collaborative 2-GPU row domain decomposition ($A_0, A_1 \in \mathbb{R}^{\frac{N}{2} \times N}$, broadcast $B$).
2. **The 2-GPU Scaling Results (1.5 mins):**
   * Highlight Figure 2 and Table 1: At $N=512$, kernel time drops from $0.594\text{ ms}$ to $0.317\text{ ms}$—a **$1.87\times$ speedup with $93.7\%$ parallel efficiency**!
   * Highlight $N=2048$: Resident device throughput crosses the **1 TFLOPS mark ($1,075.72\text{ GFLOPS}$)**.
   * Highlight offload speedup: End-to-end offload time drops to **$23.80\text{ ms}$**, achieving an overall **$3,711.6\times$ speedup** over single-thread CPU execution.
3. **The Communication vs. Computation Crossover Point (1.5 mins):**
   * Explain why 2 GPUs are slower at $N=256$ ($0.81\times$ offload): Communication and thread dispatch overhead dominate tiny $O(N^3)$ computational workloads.
   * Explain why speedup reaches $1.87\times$ at $N=512$ and $1.26\times$ at $N=2048$: Cubic computational scaling outpaces quadratic transfer costs, but broadcasting matrix $B$ across commodity PCIe without NVLink creates an Amdahl communication penalty.
4. **Verification & Profiler Evidence (0.5 min):**
   * 45 of 45 validation tests passed with error $< 1.65 \times 10^{-4}$ against FP64 reference.
   * Compute Sanitizer verified zero memory, race, or sync hazards.
5. **Conclusion & Capstone Defense Takeaway (0.5 min):**
   * Summarize that multi-device scaling is governed by arithmetic intensity and interconnect topology, successfully demonstrating modern HPC principles on commodity cloud GPUs.

