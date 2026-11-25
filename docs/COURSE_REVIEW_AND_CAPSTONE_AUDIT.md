# Comprehensive HPC Course Review & Capstone Project Audit
**Program:** IIT Bombay — EPGD in Data Science & Artificial Intelligence  
**Course:** ME 766: High-Performance Computing for AI and Machine Learning  
**Target Project:** Parallelisation and Optimisation of Dense Matrix Multiplication ($FP32$)  
**Repository:** `HPC_Revised_Capstone_Idea`  
**Primary Archive Inspected:** `/Users/rishabh/Downloads/HPC_Content.zip`  
**Document Identifier:** `docs/COURSE_REVIEW_AND_CAPSTONE_AUDIT.md`  
**Author:** Rishabh  
**Date:** November 2026  

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Complete Course Syllabus Reconstructed from Uploaded Material](#2-complete-course-syllabus-reconstructed-from-uploaded-material)
3. [Detailed Explanation of Concepts Taught in the Course](#3-detailed-explanation-of-concepts-taught-in-the-course)
4. [Capstone Architecture & Implementation Audit](#4-capstone-architecture--implementation-audit)
5. [Course-to-Capstone Mapping Matrix](#5-course-to-capstone-mapping-matrix)
6. [Missing Concepts & Implementation Gaps](#6-missing-concepts--implementation-gaps)
7. [Realistic Opportunities for Further Integration](#7-realistic-opportunities-for-further-integration)
8. [Hardware & Resource Feasibility Assessment](#8-hardware--resource-feasibility-assessment)
9. [Recommended Final Capstone Scope](#9-recommended-final-capstone-scope)
10. [Experimental, Profiling & Presentation Strategy](#10-experimental-profiling--presentation-strategy)
11. [Personalized Learning Roadmap for Defense Preparation](#11-personalized-learning-roadmap-for-defense-preparation)
12. [Final Recommendations & Immediate Next Steps](#12-final-recommendations--immediate-next-steps)

---

## 1. Executive Summary

This document serves as the comprehensive technical reference, pedagogical review, and architectural audit of our High-Performance Computing (HPC) capstone project for IIT Bombay's ME 766 (*HPC for AI and Machine Learning*). It bridges the theoretical foundations taught throughout the course with our practical C++ and CUDA codebase.

```
                      COURSE-TO-CAPSTONE HIGH-LEVEL ARCHITECTURE
                      
    IIT Bombay ME 766 Course Modules                   Capstone Implementation
 ┌────────────────────────────────────────┐     ┌────────────────────────────────────┐
 │ Week 1-2: Architecture, Memory, Amdahl │ ──► │ Serial Baseline & Validation Oracle │
 ├────────────────────────────────────────┤     ├────────────────────────────────────┤
 │ Week 3: OpenMP for Shared-Memory ML    │ ──► │ Multi-Core CPU Row-Parallel GEMM   │
 ├────────────────────────────────────────┤     ├────────────────────────────────────┤
 │ Week 3/5: CUDA, Tiling, Roofline Model │ ──► │ Shared-Memory Tiled CUDA Kernel    │
 ├────────────────────────────────────────┤     ├────────────────────────────────────┤
 │ Week 4: Distributed Memory & Overlap   │ ──► │ Collaborative Dual-GPU (cuda-multi)│
 ├────────────────────────────────────────┤     ├────────────────────────────────────┤
 │ Week 5 & Profilers: nsys, ncu, Scaling │ ──► │ Automated Benchmark & Sanitizers   │
 └────────────────────────────────────────┘     └────────────────────────────────────┘
```

### Key Findings of the Audit
1. **Curricular Alignment:** The course materials (`HPC_Content.zip`) are structured around a clear unifying thesis: *modern AI is fundamentally an HPC problem*. The curriculum systematically spans five distinct modules:
   * **Module 1 (Weeks 1–2):** Architectural foundations, memory hierarchy, cache line locality, and theoretical limits (Amdahl's and Gustafson's Laws).
   * **Module 2 (Week 3):** Shared-memory thread parallelism via **OpenMP** and foundational **CUDA** acceleration.
   * **Module 3 (Week 4):** Distributed-memory computing via **MPI** (point-to-point, collective operations, and data-parallel training).
   * **Module 4 (Week 5 & Profilers):** Performance scaling, the **Roofline Model**, communication-computation overlap, and modern profiling tools (Nsight Systems, Nsight Compute, Compute Sanitizer, VTune).
   * **Module 5 (Advanced):** High-Performance LLM Inference (KV cache, PagedAttention, vLLM, quantization, and TensorRT).
2. **Current Capstone Implementation Quality:** Our repository (`HPC_Revised_Capstone_Idea`) contains:
   * An independent, transposition-based 64-bit float ($FP64$) validation oracle with strict mixed tolerances ($\text{atol}=10^{-3}, \text{rtol}=10^{-3}$).
   * Five distinct computational implementations: Serial CPU ($ijk$), OpenMP row-parallel CPU, Basic 2D CUDA, Shared-Memory Tiled CUDA ($16 \times 16$), and Collaborative Dual-GPU row-sliced decomposition (`cuda-multi`).
   * Clean separation of timing scopes (`cpu_compute`, `gpu_kernel`, `gpu_resident_makespan`, and `gpu_transfer_inclusive`), preventing misleading claims about GPU speedups.
   * Reproducible automation scripts for Linux, Windows, and Kaggle environments, complete with Nsight Systems tracing and Compute Sanitizer hazard verification (zero memory leaks, race conditions, or barrier divergence errors).
3. **Critical Observations & Gaps:**
   * **The CPU Optimization Gap:** While the GPU path is heavily optimized with on-chip shared-memory tiling, the CPU implementations remain unoptimized in memory layout. The serial baseline traverses matrix $B$ down columns (stride-$N$), suffering massive cache misses. CPU cache blocking (tiling) and loop interchange ($ikj$) taught in Week 2/3 are currently absent from the C++ codebase.
   * **The MPI Absence:** Although MPI is extensively taught in Week 4 (`week4_mpi.pdf`, `MPI_Intro.pdf`, `MPI_Collective_communication.pdf`, and 58 example C programs in `codes.zip`), the capstone relies entirely on OpenMP and host threads for multi-device orchestration. It does not contain an `MPI_Init` or `MPI_Scatter`/`MPI_Gather` variant.
   * **Roofline Counter Limitation:** While an analytical Roofline model is implemented, hardware DRAM counter collection via Nsight Compute (`ncu`) failed on Kaggle due to hypervisor permissions (`ERR_NVGPUCTRPERM`), a common cloud restriction that must be clearly documented.

---

## 2. Complete Course Syllabus Reconstructed from Uploaded Material

Based on a forensic examination of the 11 PDF lecture presentations, 4 standalone Python/C scripts, and 58 C programs in `codes.zip`, the ME 766 curriculum reconstructs into five chronological modules:

```
                            ME 766 COURSE ROADMAP
                            
 [Module 1: Weeks 1-2] ──► [Module 2: Week 3] ──► [Module 3: Week 4] ──► [Module 4: Week 5] ──► [Module 5: Inference]
  - von Neumann Model       - OpenMP Shared Memory  - Distributed Memory    - Roofline Model        - Inference vs Training
  - Cache Line Locality     - Work-Sharing & Red.   - MPI Point-to-Point    - Amdahl vs Gustafson   - KV Cache Bottleneck
  - CPU vs GPU SIMT         - False Sharing & NUMA  - Collective Comms      - Strong / Weak Scaling - Quantization / TensorRT
  - Amdahl's & Gustafson    - CUDA Memory Tiling    - Ring AllReduce & DDP  - Profilers (nsys/ncu)  - PagedAttention / vLLM
```

### Module 1: Architectural Foundations, The Memory Wall & Scaling Laws (Weeks 1 & 2)
* **Primary Lecture Documents:**
  * `week 2_hpc_fundamentals.pdf` (93 slides, *ME 766: HPC for AI and Machine Learning*)
  * `Week 1 - Faculty Sessions.pdf` (31 slides)
  * `week1_online_material.pdf` & `week1_reference_mapping.pdf` (Curated external material from Stanford CS149 / CMU 15-418)
* **Accompanying Code Artifacts:**
  * `HPC_Content/cache_locality.c` (Stride-1 row-major vs stride-$N$ column-major traversal)
  * `HPC_Content/amdahl_gustafson.py` (Interactive curve generator comparing fixed-size vs scaled-size speedups)
  * `HPC_Content/train_from_scratch.py` (Pure NumPy MLP proving neural nets are sequences of GEMM operations)
  * `HPC_Content/training_cost_calculator.py` (Back-of-the-envelope laws: Compute $\approx 6PT$, Memory $\approx 16P$)
* **Detailed Topics Covered:**
  * **Segment 1: Why AI Became an HPC Problem:** Exponential compute growth in deep learning ($6PT$ FLOPs formula where $P$ is parameter count and $T$ is token count; $16P$ bytes for FP16 weights, gradients, and Adam states). Why single-machine scaling failed.
  * **Segment 2: Inside the Machine (CPU & Memory Hierarchy):** The classical von Neumann model, ALU, instruction pipelines. Registers ($<1\text{ ns}$), L1/L2/L3 caches ($1\text{--}10\text{ ns}$), DRAM ($50\text{--}100\text{ ns}$). Spatial and temporal locality. Cache lines (64 bytes). False sharing and cache coherence. Non-Uniform Memory Access (NUMA).
  * **Segment 3: GPUs and Accelerators:** Latency-optimized CPUs vs. throughput-optimized GPUs. Streaming Multiprocessors (SMs), warps (32 threads executing in lockstep), Single Instruction Multiple Threads (SIMT). GPU memory hierarchy: Registers, Shared Memory / L1 (on-chip SRAM), L2 cache, Global Memory (GDDR/HBM). Memory coalescing requirements.
  * **Segment 4: Parallel Computing Concepts:** Flynn's Taxonomy (SISD, SIMD, MISD, MIMD). Amdahl's Law (fixed-size problem speedup) vs. Gustafson's Law (scaled-size weak scaling).
  * **Segment 5: Performance Measurement:** Wall-clock vs CPU time, standard deviation, outlier filtering, and the basic Roofline model concept.

---

### Module 2: Shared-Memory Parallelism via OpenMP & CUDA Foundations (Week 3)
* **Primary Lecture Document:**
  * `week3_openmp.pdf` (91 slides, *Module 1 – Week 3: OpenMP for ML Parallelisation*)
* **Accompanying Code Artifacts in `codes.zip`:**
  * `pi_calc_omp.c`, `prime_number_count_omp.c`, `array_add.c`, `matrix_matrix_mul.c`, `matrix_vector_mul.c`
* **Detailed Topics Covered:**
  * **Segment 1: Shared-Memory Model & OpenMP:** Multi-threading within a single address space. Fork-join execution model (`#pragma omp parallel`). Thread teams, master thread, runtime thread allocation (`omp_set_num_threads`).
  * **Segment 2: Data Scoping, Synchronization & Reductions:** Scoping clauses (`shared`, `private`, `firstprivate`, `default(none)`). Race conditions. Synchronization constructs: `#pragma omp critical`, `#pragma omp atomic`, `#pragma omp barrier`. Parallel reductions (`reduction(+:sum)`).
  * **Segment 3: Work-Sharing & Loop Scheduling:** Loop work-sharing (`#pragma omp for`). Scheduling clauses: `schedule(static, chunk)`, `schedule(dynamic, chunk)`, `schedule(guided)`. Load imbalance mitigation. Loop collapse (`collapse(2)`).
  * **Segment 4: Parallelising ML Kernels & Cache Blocking:** Multi-threaded SAXPY, dot product, matrix-vector multiply, and matrix-matrix multiply (GEMM). CPU cache blocking (tiling) to keep tiles in L1/L2 cache.
  * **Segment 5: GPU Offloading & CUDA Recap:** OpenMP target offload (`#pragma omp target teams distribute`). CUDA programming fundamentals: `__global__` kernels, grid/block dimensioning, shared memory staging (`__shared__`, `__syncthreads()`), and memory coalescing.

---

### Module 3: Distributed-Memory Computing & Message Passing with MPI (Week 4)
* **Primary Lecture Documents:**
  * `week4_mpi.pdf` (93 slides, *MPI for Distributed ML Systems*)
  * `MPI_Intro.pdf` (65 slides by Dr. Mandar Gurav)
  * `MPI_Collective_communication.pdf` (39 slides by Dr. Mandar Gurav)
* **Accompanying Code Artifacts in `codes.zip`:**
  * 30+ MPI programs: `hello_world.c`, `send_receive.c`, `scatter_gather.c`, `scatter_allgather.c`, `broadcast.c`, `mpi_reduce.c`, `matrix_mul_mpi.c`, `matrix_vector_mul_mpi.c`, `mpi_cart_create.c`, `mpi_comm_split.c`, `mpi_file_*.c` (MPI-IO)
* **Detailed Topics Covered:**
  * **Segment 1: The Distributed-Memory Architecture:** Independent address spaces connected by an interconnect (Ethernet/InfiniBand). The Single Program Multiple Data (SPMD) model. Processes vs. threads.
  * **Segment 2: MPI Basics & Point-to-Point Communication:** Core environment: `MPI_Init`, `MPI_Finalize`, `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_COMM_WORLD`. Blocking point-to-point: `MPI_Send`, `MPI_Recv`. Communication envelopes: buffer, count, datatype, destination/source rank, message tag, communicator. Deadlocks and circular wait conditions.
  * **Segment 3: Cost Model of a Message:** Hockney latency-bandwidth model:
    $$T_{\text{comm}} = \alpha + \beta \cdot m$$
    where $\alpha$ is latency/startup overhead, $\beta$ is per-byte transfer time ($1/\text{Bandwidth}$), and $m$ is message size.
  * **Segment 4: Collective Communication:**
    * Synchronization: `MPI_Barrier`.
    * One-to-All / All-to-One: `MPI_Bcast`, `MPI_Scatter`, `MPI_Gather`.
    * All-to-All: `MPI_Allgather`, `MPI_Alltoall`.
    * Reductions: `MPI_Reduce`, `MPI_Allreduce` with predefined operators (`MPI_SUM`, `MPI_MAX`, etc.).
  * **Segment 5: Advanced MPI & Distributed ML:** Non-blocking communications (`MPI_Isend`, `MPI_Irecv`, `MPI_Wait`, `MPI_Test`) for communication-computation overlap. GPU-Aware MPI and CUDA IPC. Distributed Data Parallel (DDP) training: Ring AllReduce gradient synchronization algorithm.

---

### Module 4: Performance Analysis, Scaling & Profiling Tools (Week 5 & Profilers)
* **Primary Lecture Documents:**
  * `week5g_performance_scaling.pdf` (101 slides, *Performance Analysis and Profiling*)
  * `Profilers.pdf` (35 slides, *Profiling for Performance*)
* **Detailed Topics Covered:**
  * **Segment 1: Correct Benchmarking Methodology:** Wall-clock vs CPU time. Avoiding cold-start cache distortions through warm-up iterations. Statistical reporting using medians and Interquartile Range (IQR) rather than unconstrained averages.
  * **Segment 2: The Roofline Model:**
    * Operational / Arithmetic Intensity ($I$):
      $$I = \frac{\text{Floating-Point Operations (FLOPs)}}{\text{DRAM Bytes Transferred (Bytes)}}$$
    * Performance Ceiling:
      $$P = \min\left(P_{\text{peak}}, \; I \times B_{\text{peak}}\right)$$
    * Ridge Point ($I^* = P_{\text{peak}} / B_{\text{peak}}$): Dividing memory-bandwidth-bound and compute-bound regimes.
  * **Segment 3: Advanced Scaling & Bottlenecks:** Strong scaling vs. weak scaling. The Universal Scalability Law (USL) incorporating contention ($\sigma$) and coherency ($\kappa$).
  * **Segment 4: Profiling Workflow & Toolchains:**
    * Sampling profilers (low overhead) vs. instrumentation profilers (exact counts, high overhead).
    * CPU Profilers: `gprof`, Linux `perf`, Intel VTune.
    * GPU Profilers: NVIDIA **Nsight Systems (`nsys`)** for system-wide timeline tracing (PCIe copies, kernel durations, host overheads); NVIDIA **Nsight Compute (`ncu`)** for kernel-level hardware performance counters (warp occupancy, memory pipe throughput, Speed-of-Light analysis); NVIDIA **Compute Sanitizer** (`memcheck`, `racecheck`, `synccheck`).

---

### Module 5: High-Performance LLM Inference (Advanced AI Acceleration)
* **Primary Lecture Document:**
  * `inference.pdf` (68 slides, *High-Performance Inference*)
* **Detailed Topics Covered:**
  * **Training vs. Inference Workloads:** Training is compute-bound ($FP16/BF16$ GEMM over large batch sizes). Autoregressive generation is memory-bandwidth bound (batch size 1 or small, loading millions of weights for a single token generation).
  * **The KV Cache:** Autoregressive attention state caching. Memory footprint formula:
    $$\text{KV Cache Size} = 2 \times 2 \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times \text{seq\_len} \times \text{batch\_size} \times \text{bytes\_per\_elem}$$
  * **Quantization:** Reducing memory pressure via $FP8$, $INT8$, and $INT4$ representations. Weight-only quantization vs. activation/KV cache quantization.
  * **Modern Serving Systems:** Kernel fusion (FlashAttention), vLLM and **PagedAttention** (eliminating internal/external memory fragmentation in KV cache management using virtual memory concepts), and TensorRT-LLM.

---

## 3. Detailed Explanation of Concepts Taught in the Course

### 3.1 Cache Locality & The Memory Wall
* **What it means:** Modern CPUs operate at clock cycles under $0.5\text{ ns}$, but fetching data from main memory (DRAM) requires $50\text{--}100\text{ ns}$ (hundreds of cycles of CPU stalling). To mitigate this, processors fetch memory in continuous 64-byte chunks called **cache lines** into multi-level caches (L1, L2, L3).
  * *Spatial Locality:* If memory address $x$ is accessed, nearby addresses ($x+1, x+2$) will likely be accessed soon.
  * *Temporal Locality:* If memory address $x$ is accessed, it will likely be accessed again in the near future.
* **Why it matters in HPC:** Arithmetic is practically free; memory movement is expensive. Algorithms that traverse data contiguously (stride-1) achieve orders of magnitude higher throughput than non-contiguous algorithms.
* **Course Presentation:** Demonstrated in `cache_locality.c` and slides 25–28 of `week 2_hpc_fundamentals.pdf`, where summing an $N \times N$ matrix row-by-row (stride-1) is contrasted with column-by-column (stride-$N$).
* **Capstone Status:** **Partially Implemented.** The serial CPU baseline ([`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp), `multiply_serial`) uses a standard $ijk$ loop, which traverses matrix $B$ with stride-$N$, deliberately exhibiting this bottleneck. However, the optimized loop interchange ($ikj$) or CPU cache blocking taught in Week 2/3 was not implemented on the CPU side.

---

### 3.2 Flynn's Taxonomy: SIMD & SIMT
* **What it means:** 
  * *SIMD (Single Instruction, Multiple Data):* A single CPU core executes one vector instruction (e.g., AVX2, AVX-512, ARM Neon) across multiple data lanes simultaneously (e.g., eight 32-bit floats in a 256-bit register).
  * *SIMT (Single Instruction, Multiple Threads):* NVIDIA GPU execution model where 32 parallel threads (a **warp**) execute the same instruction across independent register sets and ALUs. Divergence occurs if threads within a warp take different execution paths (`if/else`).
* **Why it matters in HPC:** Modern hardware derives the vast majority of its theoretical peak GFLOPS from data parallelism (SIMD vector units on CPUs and SIMT execution units on GPUs).
* **Course Presentation:** Slides 41–44 of `week 2_hpc_fundamentals.pdf` explain SMs, warps, and how deep learning tensor contractions map to SIMT.
* **Capstone Status:** **Fully Implemented on GPU.** The GPU kernels ([`src/gpu.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu.cu) and [`src/gpu_multi.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu_multi.cu)) dispatch 2D blocks of $16 \times 16 = 256$ threads (8 warps per block), executing identical arithmetic instructions in lockstep without warp divergence.

---

### 3.3 Shared-Memory Parallelism via OpenMP
* **What it means:** A multi-threaded programming model where all CPU threads share a single physical or virtual memory address space. Parallelism is created using compiler directives (`#pragma omp ...`).
* **Why it matters in HPC:** Enables easy utilization of multi-core CPUs without rewriting data structures into isolated message-passing domains.
* **Course Presentation:** Detailed throughout `week3_openmp.pdf`. Covers thread pool management (`#pragma omp parallel`), loop work-sharing (`#pragma omp for`), scheduling strategies (`static`, `dynamic`), and race condition prevention (`critical`, `atomic`, `reduction`).
* **Capstone Status:** **Implemented.** [`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp) (`multiply_openmp`) parallelizes the outer loop over matrix rows using `#pragma omp parallel for schedule(static)`.

---

### 3.4 GPU Memory Hierarchy & On-Chip Shared Memory Tiling
* **What it means:** 
  * *Global Memory:* Large, high-latency off-chip DRAM (GDDR6 on Tesla T4).
  * *Shared Memory:* High-speed, on-chip scratchpad SRAM (up to 64 KB per SM on Turing) shared among all threads in a thread block, with latency comparable to L1 cache (1–2 cycles).
  * *Tiling:* An algorithmic transformation where sub-matrices (tiles) are cooperatively loaded from Global Memory into Shared Memory, reused multiple times from SRAM, and synchronized using barrier primitives (`__syncthreads()`).
* **Why it matters in HPC:** In naive GPU matrix multiplication, each thread reads $2N$ floats directly from global DRAM, causing extreme bandwidth saturation. Tiling by factor $T$ reduces DRAM traffic by $T\times$, shifting execution from memory-bound to compute-bound.
* **Course Presentation:** Slides 59–64 of `week3_openmp.pdf` and slide 44 of `week 2_hpc_fundamentals.pdf`.
* **Capstone Status:** **Exemplary Implementation.** [`src/gpu.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu.cu) (`tiled_matmul`) allocates `__shared__ float as[16][16]` and `bs[16][16]`, staging $16 \times 16$ tiles with barrier synchronization across phases $k \in [0, N-1]$.

---

### 3.5 Amdahl's Law, Gustafson's Law & Scaling Metrics
* **What it means:**
  * *Amdahl's Law (Strong Scaling):* Assumes problem size $W$ is fixed. If fraction $s = 1 - f$ is strictly serial, the maximum speedup on $p$ processors is bounded by:
    $$S_p = \frac{1}{(1-f) + \frac{f}{p}} \quad \xrightarrow{p \to \infty} \quad \frac{1}{1-f}$$
  * *Gustafson's Law (Weak Scaling):* Assumes problem size scales with available processors ($W \propto p$). Parallel work expands, yielding scaled speedup:
    $$S_p = p - (1-f)(p-1)$$
* **Why it matters in HPC:** Dictates when adding more processors or GPUs is beneficial versus when non-parallelizable bottlenecks (PCIe transfer, synchronization, serial sections) eliminate further gains.
* **Course Presentation:** Slides 61–65 of `week 2_hpc_fundamentals.pdf`, slides 45–55 of `week5g_performance_scaling.pdf`, and the standalone script `amdahl_gustafson.py`.
* **Capstone Status:** **Empirically Proven.** Demonstrated in [`docs/report_template_rishabh_2GPU.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/report_template_rishabh_2GPU.md) and [`evidence/completion/kaggle-core/report/core_report.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/evidence/completion/kaggle-core/report/core_report.md). At $N=256$, multi-GPU is slower than single-GPU ($0.81\times$) due to PCIe broadcast overhead; at $N=512$, it reaches near-linear scaling ($1.87\times$ speedup, $93.7\%$ efficiency); at $N=2048$, PCIe broadcast of matrix $B$ caps efficiency to $\sim 63\%$.

---

### 3.6 The Roofline Model & Arithmetic Intensity
* **What it means:** A 2D performance model plotting Computational Performance ($GFLOPS$) on the y-axis against Arithmetic Intensity ($FLOPs/Byte$) on the x-axis. It bounds achievable performance by:
  $$P = \min\left(P_{\text{peak}}, \; I \times B_{\text{peak}}\right)$$
  The intersection of the horizontal compute ceiling and diagonal bandwidth ceiling defines the **ridge point** ($I^*$). Algorithms with $I < I^*$ are memory-bandwidth bound; algorithms with $I > I^*$ are compute-bound.
* **Why it matters in HPC:** Prevents developers from attempting arithmetic optimizations on kernels that are starved for memory bandwidth.
* **Course Presentation:** Slides 75–85 of `week 2_hpc_fundamentals.pdf` and slides 24–44 of `week5g_performance_scaling.pdf`.
* **Capstone Status:** **Implemented & Documented.** [`evidence/completion/kaggle-core/report/roofline/`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/evidence/completion/kaggle-core/report/roofline/) computes theoretical arithmetic intensity ($I = 0.25\text{ FLOPs/byte}$ for naive CUDA, shifting to $I = 3.88\text{ FLOPs/byte}$ for tiled CUDA) and generates `roofline.png`.

---

## 4. Capstone Architecture & Implementation Audit

### 4.1 Actual Project Objective & Execution Flow
The capstone project evaluates the scalability, arithmetic intensity, memory hierarchy exploitation, and communication bottlenecks of dense single-precision floating-point matrix multiplication:
$$C = A \times B, \quad A, B, C \in \mathbb{R}^{N \times N}$$

```
                           CAPSTONE REPOSITORY ARCHITECTURE
                           
                 CLI Driver: src/main.cpp (--variant, --n, --tile, --threads)
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
      CPU Engine                    GPU Engine                Multi-GPU Engine
    src/matmul.cpp                  src/gpu.cu                src/gpu_multi.cu
   ┌──────────────┐             ┌─────────────────┐        ┌─────────────────────┐
   │ serial (ijk) │             │ cuda-basic      │        │ cuda-multi          │
   │ omp (static) │             │ cuda-tiled(T16) │        │ (2x Tesla T4 Slices)│
   └──────────────┘             └─────────────────┘        └─────────────────────┘
           │                            │                            │
           └────────────────────────────┼────────────────────────────┘
                                        ▼
                        Validation & Profiling Infrastructure
   ┌─────────────────────────────────────────────────────────────────────────────────┐
   │ C++ Reference: matmul::reference_fp64() (transposed ikj oracle)                 │
   │ Python Reference: scripts/validate.py (NumPy FP64, mixed tolerances)            │
   │ Sanitizers: compute-sanitizer (memcheck, racecheck, synccheck)                  │
   │ Profilers: Nsight Systems (nsys timeline) & Nsight Compute (ncu counters)       │
   └─────────────────────────────────────────────────────────────────────────────────┘
```

---

### 4.2 File-by-File Technical Breakdown

#### 1. [`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp) & [`include/matmul.hpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/include/matmul.hpp)
* **Implementations Contained:**
  * `multiply_serial(n, a, b, c)`: Baseline triple loop ($ijk$). Accesses $A[i \cdot n + k]$ (stride-1) and $B[k \cdot n + j]$ (stride-$N$).
  * `multiply_openmp(n, a, b, c, threads)`: Parallelizes the outer $i$-loop with `#pragma omp parallel for schedule(static)`.
  * `reference_fp64(inputs)`: High-precision validation oracle. Converts inputs to `double`, transposes $B$ to enable stride-1 access along both matrices, accumulates into 64-bit float, and casts back to float.
  * `validate(...)`: Compares test output against FP64 oracle using:
    $$|C_{i,j} - C^{\text{ref}}_{i,j}| \le \text{atol} + \text{rtol} \times |C^{\text{ref}}_{i,j}| \quad (\text{atol}=10^{-3}, \text{rtol}=10^{-3})$$

#### 2. [`src/gpu.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu.cu) & [`include/gpu.hpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/include/gpu.hpp)
* **Implementations Contained:**
  * `basic_matmul`: Naive CUDA kernel. Dispatches a 2D grid of $16 \times 16$ thread blocks. Every thread computes one element $C[\text{row}, \text{col}]$ by fetching $2N$ floats directly from global DRAM.
  * `tiled_matmul`: Shared-memory tiled kernel. Uses `__shared__ float as[16][16]` and `bs[16][16]`. Collaboratively stages $16 \times 16$ chunks into SRAM, issues `__syncthreads()`, computes dot products from SRAM, and synchronizes before loading the next phase. Includes boundary guards for arbitrary matrix dimensions $N$.
  * `GpuRunner`: Manages CUDA lifecycle, streams, device memory allocation (`cudaMalloc`), host-to-device transfers (`cudaMemcpy`), kernel dispatch, and hardware event timing (`cudaEventRecord`).

#### 3. [`src/gpu_multi.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu_multi.cu) & [`include/gpu_multi.hpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/include/gpu_multi.hpp)
* **Implementation Contained:**
  * `MultiGpuRunner` & `tiled_matmul_rect`: Multi-device collaborative execution. Partitions matrix $A$ row-wise into $A_0 \in \mathbb{R}^{\frac{N}{2} \times N}$ and $A_1 \in \mathbb{R}^{\frac{N}{2} \times N}$. Replicates matrix $B$ across both devices. Spawns two concurrent host threads (via `std::async`) driving independent CUDA contexts and streams on GPU 0 and GPU 1.
  * Dispatches a specialized rectangular tiled kernel `tiled_matmul_rect` with grid dimensions adjusted for $\frac{N}{2}$ rows.
  * Gathers resulting halves $C_0$ and $C_1$ back to host memory.

#### 4. [`src/main.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/main.cpp)
* Command-line benchmarking harness supporting:
  * `--variant`: `serial`, `omp`, `cuda-basic`, `cuda-tiled`, `cuda-multi`.
  * `--n`: Matrix dimension.
  * `--tile`: Tile size (default 16).
  * `--threads`: Requested CPU threads.
  * `--profile-scope`: Resident device kernel (`kernel`) vs end-to-end offload (`operation`).

---

### 4.3 Detailed Status of All Implementations

| Implementation | HPC Concept | Source Files | Status | Validation Evidence | Performance Evidence |
|---|---|---|---|---|---|
| **V0: Serial CPU** | Baseline triple-loop ($ijk$), stride-$N$ cache penalty | `src/matmul.cpp` | **Benchmarked & Profiled** | Passed 45/45 independent NumPy FP64 checks | $22.8\text{ ms}$ ($N=256$) to $88.3\text{ s}$ ($N=2048$) |
| **V1: OpenMP CPU** | Shared-memory multi-threading, static scheduling | `src/matmul.cpp` | **Benchmarked & Profiled** | Passed 45/45 independent NumPy FP64 checks | $1.97\times$ speedup on 4 threads at $N=2048$ ($44.8\text{ s}$) |
| **V2: Basic CUDA** | 2D thread grid, uncoalesced DRAM accesses | `src/gpu.cu` | **Benchmarked & Profiled** | Zero sanitizer errors; passed 45/45 FP64 checks | $225.7\text{ GFLOPS}$ ($N=512$) to $480.4\text{ GFLOPS}$ ($N=2048$) |
| **V3: Tiled CUDA** | SRAM tiling ($16 \times 16$), barrier synchronization | `src/gpu.cu` | **Benchmarked & Profiled** | 0 race hazards (`racecheck`); 0 sync errors (`synccheck`) | $854.7\text{ GFLOPS}$ ($N=2048$, $1.78\times$ over Basic) |
| **V4: Dual-GPU (`cuda-multi`)** | 1D row domain decomposition, concurrent streams | `src/gpu_multi.cu` | **Benchmarked & Profiled** | Verified across all shapes ($N=1$ to $2048$); 0 leaks | **$1,075.7\text{ GFLOPS}$** ($N=2048$); $3,711\times$ vs CPU |
| **CPU Cache Blocking** | Multi-level cache reuse on CPU | — | **Proposed / Missing** | None | None |
| **SIMD Vectorization** | Explicit AVX2 / OpenMP `#pragma omp simd` | — | **Compiler-Implicit Only** | None | None |
| **MPI Distributed** | Multi-node message passing across discrete address spaces | — | **Proposed / Missing** | None | None |

---

## 5. Course-to-Capstone Mapping Matrix

| Course Concept | What We Learned in Course | Where It Appears in Capstone | How It Is Implemented | Current Coverage | Opportunity to Improve |
|---|---|---|---|---|---|
| **Memory Wall & Cache Locality** | DRAM latency ($100\text{ ns}$) vs cache ($1\text{ ns}$); spatial/temporal locality; stride-1 vs stride-$N$ (`cache_locality.c`) | `src/matmul.cpp` (`multiply_serial`) | Traverses matrix $B$ with stride-$N$, triggering cache line thrashing | **Demonstrated as Baseline Defect** | Implement loop interchange ($ikj$) and CPU cache tiling to demonstrate CPU optimization |
| **SIMD Vectorization** | Vector registers, packed arithmetic, compiler auto-vectorization | `CMakeLists.txt` (`-O3 -ffp-contract=off`) | Handled implicitly by GCC optimization flags; no explicit vector pragmas | **Implicit Only** | Add explicit `#pragma omp simd` or AVX intrinsics to measure pure vector speedup |
| **Shared-Memory Parallelism** | OpenMP fork-join model, thread affinity, static vs dynamic scheduling (`week3_openmp.pdf`) | `src/matmul.cpp` (`multiply_openmp`) | `#pragma omp parallel for schedule(static)` over matrix rows | **Fully Implemented** | Benchmark and compare `schedule(dynamic)` and `schedule(guided)` under synthetic load imbalance |
| **False Sharing & Race Conditions** | Cache line invalidation (64 bytes) across cores; data scoping clauses (`race_demo.c`) | `src/matmul.cpp` | Slices output matrix $C$ into contiguous row blocks; completely avoids false sharing | **Properly Avoided by Design** | Create an intentional false-sharing test fixture (interleaved columns) to quantify cache invalidation penalty |
| **SIMT GPU Architecture** | Warps of 32 threads, lockstep execution, warp divergence | `src/gpu.cu` & `src/gpu_multi.cu` | Blocks of $16 \times 16 = 256$ threads (8 warps); uniform branching | **Fully Implemented** | Document warp occupancy using Nsight Compute metrics |
| **GPU Shared-Memory Tiling** | On-chip SRAM buffers, cooperative thread loading, `__syncthreads()` (`week3_openmp.pdf`) | `src/gpu.cu` (`tiled_matmul`) | $16 \times 16$ `__shared__` arrays with phased barrier synchronization | **Fully Implemented** | Benchmark non-square or different tile sizes ($8 \times 8$, $32 \times 32$) to show register/SRAM pressure |
| **Distributed Domain Decomposition** | Slicing data structures across independent execution units (`week4_mpi.pdf`) | `src/gpu_multi.cu` (`MultiGpuRunner`) | 1D row slicing of matrix $A$ across two Tesla T4 GPUs with broadcast of matrix $B$ | **Fully Implemented (via CUDA Multi-Device)** | Transition or wrap orchestration in MPI (`MPI_Scatter` / `MPI_Gather`) |
| **Message Cost Model ($\alpha + \beta m$)** | Startup latency ($\alpha$) vs transmission bandwidth ($\beta m$) | `src/gpu_multi.cu` | PCIe Host-to-Device transfer of matrix $B$ ($O(N^2)$) vs compute ($O(N^3)$) | **Demonstrated Architecturally** | Model PCIe bandwidth vs kernel compute time analytically to predict crossover point |
| **Roofline Model** | Operational intensity ($FLOPs/Byte$), compute ceiling, bandwidth ceiling (`week5g_performance_scaling.pdf`) | `evidence/completion/kaggle-core/report/roofline/` | Analytical calculation ($I_{\text{naive}}=0.25$, $I_{\text{tiled}}=3.88\text{ FLOPs/byte}$) | **Modeled Analytically** | Capture hardware DRAM throughput counters on local hardware where permissions allow |
| **Amdahl's & Gustafson's Laws** | Strong scaling bound vs weak scaling potential (`amdahl_gustafson.py`) | `docs/report_template_rishabh_2GPU.md` | Empirical proof: 2 GPUs slower at $N=256$ ($0.81\times$), near-linear at $N=512$ ($1.87\times$) | **Exemplary Evidence** | Add weak scaling benchmark where matrix size scales with thread/GPU count |
| **HPC Profiling Suites** | Timeline tracing (Nsight Systems), hardware counters (Nsight Compute), sanitizers (`Profilers.pdf`) | `scripts/profile_project.py` | Automated Nsight Systems tracing and Compute Sanitizer check suite | **Fully Implemented** | Document cloud counter permission limitations transparently |
| **MPI (Message Passing Interface)** | Process isolation, `MPI_Send`/`Recv`, `MPI_Bcast`, Ring AllReduce (`week4_mpi.pdf`, `MPI_Intro.pdf`) | Absent from active codebase | Absent | **Missing** | Implement an MPI distributed GEMM wrapper using `MPI_Scatterv` and `MPI_Gatherv` |

---

## 6. Missing Concepts & Implementation Gaps

```
                            IDENTIFIED CODEBASE GAPS
                            
      ┌─────────────────────────────────┬─────────────────────────────────┐
      │     CPU Architectural Gaps      │   Distributed Computing Gaps    │
      ├─────────────────────────────────┼─────────────────────────────────┤
      │ • No CPU Cache Blocking (Tiling)│ • Zero MPI implementations      │
      │ • Suboptimal loop order (ijk)   │ • PCIe duplication of Matrix B  │
      │ • No explicit SIMD vectorization│ • Host-thread sync bottlenecks  │
      └─────────────────────────────────┴─────────────────────────────────┘
```

1. **Absence of CPU Cache Blocking & Loop Interchange:**
   * *The Issue:* Our `multiply_serial` in `src/matmul.cpp` uses the naive $ijk$ order. When $N=2048$, this takes $88.3\text{ seconds}$ because reading column $j$ of matrix $B$ incurs a cache miss on almost every inner-loop iteration.
   * *The Gap:* Simply swapping the inner loops to $ikj$ keeps the accumulation in register and accesses both $B$ and $C$ with contiguous stride-1 access, typically providing a **$5\times$ to $10\times$ speedup on the CPU without any threading!** Adding 2D cache blocking on the CPU would directly reflect Week 3's teachings (`week3_openmp.pdf`, Slide 41).
2. **Absence of MPI (Message Passing Interface):**
   * *The Issue:* Two full lecture decks (`week4_mpi.pdf` and `MPI_Intro.pdf`, totaling 158 slides) and 30+ programs in `codes.zip` focus on MPI. The capstone currently achieves multi-device execution using C++ host threads (`std::async`) and CUDA runtime calls on a single machine.
   * *The Gap:* We do not have an implementation of distributed-memory computing across isolated address spaces using `MPI_Init`, `MPI_Scatter`, and `MPI_Gather`.
3. **Hardware Counter Limitation in Cloud Profiling:**
   * *The Issue:* Nsight Compute (`ncu`) failed on Kaggle with `ERR_NVGPUCTRPERM`.
   * *The Gap:* The Roofline plot relies on theoretical/analytical arithmetic intensity rather than measured hardware DRAM bytes. While completely acceptable given cloud virtualization constraints, this must be clearly documented.
4. **Redundant Host-to-Device Transfer of Matrix B:**
   * *The Issue:* In `src/gpu_multi.cu`, Matrix $B$ is transferred across the PCIe bus twice (once to GPU 0 and once to GPU 1).
   * *The Gap:* While this accurately reflects 1D row decomposition without Peer-to-Peer NVLink, it represents a known communication bottleneck that bounds 2-GPU efficiency to $\sim 63\%$ at large sizes.

---

## 7. Realistic Opportunities for Further Integration

```
                      OPTIMIZATION OPPORTUNITY MATRIX
                      
   High Impact │  [1] Loop Interchange (ikj)    [3] MPI Multi-Node Wrapper
               │  [2] CPU OpenMP + SIMD Tiling
  Performance  │
     Return    │  [4] CUDA Pinned Host Memory
               │  [5] OpenMP Schedule Study
    Low Impact │                                [6] CUDA FP16 Tensor Cores
               └──────────────────────────────────────────────────────────
                 Low Difficulty                       High Difficulty
                                Implementation Effort
```

### Rank 1: CPU Loop Interchange ($ikj$) & Cache Blocking
* **Concept:** Algorithmic memory hierarchy optimization.
* **Bottleneck Addressed:** CPU DRAM latency and cache-line thrashing during matrix $B$ column traversal.
* **Implementation Plan:**
  Add `multiply_serial_ikj` to `src/matmul.cpp`:
  ```cpp
  // By interchanging j and k, the innermost loop accesses B and C with stride-1!
  for (size_t i = 0; i < n; ++i) {
      for (size_t k = 0; k < n; ++k) {
          float r = a[i * n + k];
          for (size_t j = 0; j < n; ++j) {
              c[i * n + j] += r * b[k * n + j];
          }
      }
  }
  ```
* **Effort & Feasibility:** **Very Low effort (1 hour), Extremely High Learning Return.** Demonstrates spatial locality on ordinary laptops without requiring a GPU.

---

### Rank 2: CPU OpenMP Loop Scheduling & SIMD Study
* **Concept:** Multi-core load balancing and explicit vectorization.
* **Bottleneck Addressed:** Uneven core utilization and idle execution slots.
* **Implementation Plan:**
  Compare `#pragma omp parallel for schedule(static)` with `schedule(dynamic, 16)` and add `#pragma omp simd` to the innermost loop in `src/matmul.cpp`.
* **Effort & Feasibility:** **Low effort (2 hours).** Can be benchmarked directly on any multicore CPU.

---

### Rank 3: MPI-Based Multi-Process Distributed GEMM
* **Concept:** Distributed-memory message passing across discrete address spaces.
* **Bottleneck Addressed:** Scaling beyond a single physical machine address space.
* **Implementation Plan:**
  Create `src/mpi_matmul.cpp`:
  * Rank 0 initializes matrices $A$ and $B$.
  * Rank 0 broadcasts $B$ to all ranks using `MPI_Bcast`.
  * Rank 0 scatters rows of $A$ to worker ranks using `MPI_Scatter`.
  * Each rank computes its local sub-matrix $C_{\text{local}} = A_{\text{local}} \times B$.
  * Ranks gather results back to Rank 0 using `MPI_Gather`.
* **Effort & Feasibility:** **Moderate effort (1 day).** Can run locally on a laptop using 2 to 4 MPI processes (`mpirun -np 4 ./matmul_mpi`). Directly incorporates Week 4 materials.

---

### Rank 4: CUDA Pinned (Page-Locked) Host Memory
* **Concept:** Asynchronous PCIe direct memory access (DMA).
* **Bottleneck Addressed:** Host-to-device and device-to-host PCIe transfer latency.
* **Implementation Plan:**
  In `src/gpu.cu` and `src/gpu_multi.cu`, replace `malloc` / `std::vector` with `cudaMallocHost()` (pinned memory) to allow the GPU DMA controller to read host memory directly without CPU staging.
* **Effort & Feasibility:** **Low to Moderate effort (3 hours).** Feasible on Kaggle NVIDIA T4 GPUs.

---

## 8. Hardware & Resource Feasibility Assessment

```
                            HARDWARE EXECUTION MATRIX
                            
  [Apple MacBook Air (M-Series)] ──► • Serial Baseline ($ijk$ vs $ikj$)
                                     • OpenMP Thread Scaling (1 to 4 Cores)
                                     • Multi-Process MPI Simulation (mpirun -np 4)
                                     • Compiler Auto-Vectorization (ARM Neon)
                                     
  [Kaggle Cloud (NVIDIA T4 x2)]  ──► • Basic CUDA Kernel ($16 \times 16$ Blocks)
                                     • Shared-Memory Tiled CUDA Kernel
                                     • Collaborative 2-GPU Domain Decomposition
                                     • Nsight Systems Timeline Traces
                                     • Compute Sanitizer Hazard Analysis
```

### 1. Apple Silicon (MacBook Air M-Series / ARM64)
* **What works:**
  * Multi-core CPU OpenMP benchmarking (using `libomp` via Homebrew: `brew install libomp`).
  * MPI multi-process experiments (using OpenMPI: `brew install open-mpi`). You can spawn 2, 4, or 8 MPI ranks locally on your CPU cores (`mpirun -np 4 ...`).
  * Cache locality experiments (`cache_locality.c`) and loop interchange ($ijk$ vs $ikj$).
* **What DOES NOT work:**
  * NVIDIA CUDA (`nvcc`, `cudaMalloc`, `__global__`). Apple Silicon uses Apple's proprietary Metal API, not CUDA. Attempting to run `matmul_gpu` locally will fail.

### 2. Kaggle Cloud Environment (NVIDIA Tesla T4 × 2)
* **What works:**
  * Compiling real CUDA 12/13 kernels targeting compute capability `sm_75`.
  * Measuring resident GPU kernel timings and PCIe transfer-inclusive offload timings.
  * Multi-GPU collaborative domain decomposition across two physical T4 GPUs (`GPU T4 x2`).
  * NVIDIA Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`).
  * NVIDIA Nsight Systems (`nsys`) for CLI timeline tracing.
* **What DOES NOT work:**
  * Nsight Compute hardware performance counters (`ncu`) fail due to cloud hypervisor restrictions (`ERR_NVGPUCTRPERM`). Do not attempt to bypass container security.

---

## 9. Recommended Final Capstone Scope

```
                      RECOMMENDED CAPSTONE TIERS
                      
  ┌────────────────────────────────────────────────────────────────────────┐
  │ TIER A: Minimum Viable Submission (CURRENT STATE - ALREADY DONE)       │
  │ • Retain existing 5 variants (Serial, OpenMP, Basic, Tiled, 2-GPU)     │
  │ • Submit existing 1-GPU & 2-GPU reports + Kaggle benchmark evidence    │
  ├────────────────────────────────────────────────────────────────────────┤
  │ TIER B: Strong Submission (RECOMMENDED - 1 TO 2 DAYS EFFORT)           │
  │ • Everything in Tier A                                                 │
  │ • Add CPU Loop Interchange (ikj) to fix the CPU cache bottleneck       │
  │ • Add OpenMP Scheduling Study (static vs dynamic vs guided)            │
  │ • Produce unified Roofline & Communication Crossover diagrams          │
  ├────────────────────────────────────────────────────────────────────────┤
  │ TIER C: Stretch Submission (ADVANCED - 4 TO 5 DAYS EFFORT)             │
  │ • Everything in Tier B                                                 │
  │ • Add an explicit MPI Distributed Matrix Multiplication variant        │
  │ • Implement CUDA Pinned Host Memory for async PCIe DMA transfers       │
  └────────────────────────────────────────────────────────────────────────┘
```

> **Team Action Plan:** Target **Tier B (Strong Submission)**. We have already completed Tier A. Adding CPU loop interchange ($ikj$) and OpenMP scheduling comparisons will bridge the gap between CPU and GPU optimizations, directly demonstrating Module 1 and Module 2 concepts without requiring any risky structural refactoring.

---

## 10. Experimental, Profiling & Presentation Strategy

```
                       FIVE PILLARS OF HPC PERFORMANCE DEFENSE
                       
    1. Validation      2. Timing Scope       3. Memory Hierarchy   4. Scaling Bounds    5. Sanitizer Proof
       Correctness        Separation            Exploitation          (Amdahl's Law)       Zero Hazards
   ┌───────────────┐  ┌───────────────┐     ┌───────────────┐     ┌───────────────┐    ┌───────────────┐
   │ 45/45 Passed  │  │ Pure Kernel vs│     │ Global DRAM vs│     │ Crossover Pt. │    │ memcheck: 0   │
   │ FP64 Oracle   │  │ PCIe Offload  │     │ On-Chip SRAM  │     │ 256 vs 2048   │    │ racecheck: 0  │
   │ atol/rtol 1e-3│  │ Wall-Clock    │     │ 16x Data Reuse│     │ 93.7% at N=512│    │ synccheck: 0  │
   └───────────────┘  └───────────────┘     └───────────────┘     └───────────────┘    └───────────────┘
```

### The 5 Essential Plots to Feature in Our Defense

```carousel
![Figure 1: Runtime Scaling by Size](figures_2gpu/runtime_by_size.png)
<!-- slide -->
![Figure 2: GPU Shared-Memory Tiling Speedup](figures_2gpu/gpu_tiling_speedup.png)
<!-- slide -->
![Figure 3: GPU Timing Breakdown (PCIe vs Kernel)](figures_2gpu/gpu_timing_breakdown.png)
<!-- slide -->
![Figure 4: CPU OpenMP Thread Scaling](figures_2gpu/cpu_scaling.png)
<!-- slide -->
![Figure 5: Numerical Error vs FP64 Oracle](figures_2gpu/numerical_error.png)
```

1. **Figure 1: Log-Log Runtime by Problem Size ($N=256$ to $2048$):**
   * *What it proves:* Visualizes the cubic growth ($O(N^3)$) of serial CPU execution ($88.3\text{ s}$ at $N=2048$) versus the flat, highly-parallel occupancy of CUDA kernels ($15.9\text{ ms}$ on 2 GPUs).
2. **Figure 2: GPU Tiling Speedup (Basic vs. Tiled):**
   * *What it proves:* Staging $16 \times 16$ blocks in shared SRAM reduces DRAM accesses by $16\times$, delivering a pure kernel speedup of **$1.78\times$ to $2.32\times$**.
3. **Figure 3: GPU Timing Breakdown (Transfer vs. Kernel Compute):**
   * *What it proves:* Demonstrates the **Communication-to-Computation Crossover Point**. At $N=256$, PCIe transfer time represents $\sim 80\%$ of runtime. At $N=2048$, resident computation dominates ($\sim 65\%$), justifying GPU offload.
4. **Figure 4: CPU OpenMP Thread Scaling & Parallel Efficiency:**
   * *What it proves:* Evaluates multi-core CPU scaling across 1, 2, and 4 threads, showing near-linear speedup at $N=512$ ($2.09\times$ on 2 threads, $104\%$ efficiency due to aggregate cache capacity).
5. **Figure 5: Numerical Error Verification:**
   * *What it proves:* Confirms absolute correctness across all matrix sizes ($|C - C^{\text{ref}}| < 1.65 \times 10^{-4}$), demonstrating that speedups were achieved without sacrificing numerical stability.

---

## 11. Personalized Learning Roadmap for Defense Preparation

```
                            DEFENSE STUDY ROADMAP
                            
  [Stage 1: Core Architecture] ──► [Stage 2: OpenMP & CPU Caches] ──► [Stage 3: CUDA & Tiling] ──► [Stage 4: Multi-GPU & Scaling]
   - Cache lines (64 bytes)         - Fork-join model                  - SMs, warps (32 threads)     - 1D domain decomposition
   - Stride-1 vs Stride-N           - Work-sharing (static)            - Shared memory (__shared__)  - Broadcast of Matrix B
   - Latency vs throughput          - Reductions & false sharing       - Barrier (__syncthreads())   - Amdahl communication penalty
```

### Stage 1: Memory Hierarchy, Cache Locality & Hardware Latencies
* **Lecture Reference:** `week 2_hpc_fundamentals.pdf`, Slides 18–38; `cache_locality.c`.
* **Project Files to Study:** [`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp) (`multiply_serial`).
* **Hands-on Micro-Experiment:**
  Compile and run `cache_locality.c`:
  ```bash
  gcc -O2 /Users/rishabh/Downloads/HPC_Content_extracted/HPC_Content/cache_locality.c -o cache_locality
  ./cache_locality 4096
  ```
  Observe the execution time difference between row traversal and column traversal.
* **Viva Question You Must Be Ready to Answer:**
  > *"Why is multiplying matrices with naive $ijk$ loops inefficient on modern CPUs even if compiled with `-O3`?"*  
  > **Answer:** Because reading matrix $B$ down columns ($B[k \cdot N + j]$) strides through memory by $N \times 4$ bytes. Since a cache line is only 64 bytes, every single read brings in 16 floats but uses only one, evicting previous lines and stalling the CPU on main memory latency ($50\text{--}100\text{ ns}$).

---

### Stage 2: Shared-Memory Parallelism with OpenMP
* **Lecture Reference:** `week3_openmp.pdf`, Slides 4–34.
* **Project Files to Study:** [`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp) (`multiply_openmp`).
* **Key Concept to Master:**
  * Understand why `#pragma omp parallel for schedule(static)` assigns contiguous blocks of rows to each thread, ensuring threads write to completely disjoint memory addresses in $C$ and completely avoiding **false sharing**.
* **Viva Question You Must Be Ready to Answer:**
  > *"What is false sharing, and how does your OpenMP implementation prevent it?"*  
  > **Answer:** False sharing occurs when threads on different cores update different variables that reside on the same 64-byte cache line, causing constant cache invalidations. Our code prevents this by slicing matrix $C$ into large blocks of contiguous rows; each thread writes to its own isolated row range, ensuring no two threads touch the same cache line.

---

### Stage 3: CUDA Thread Hierarchy & Shared-Memory Tiling
* **Lecture Reference:** `week 2_hpc_fundamentals.pdf`, Slides 39–50; `week3_openmp.pdf`, Slides 56–64.
* **Project Files to Study:** [`src/gpu.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu.cu) (`basic_matmul` vs `tiled_matmul`).
* **Key Code Section to Understand (`src/gpu.cu`):**
  ```cuda
  __shared__ float as[16][16];
  __shared__ float bs[16][16];
  // Cooperative loading: each thread loads 1 element of A and 1 of B
  as[threadIdx.y][threadIdx.x] = A[...];
  bs[threadIdx.y][threadIdx.x] = B[...];
  __syncthreads(); // Barrier: wait for all 256 threads to finish loading
  // Compute: accumulate partial dot products from SRAM (1-2 cycle latency)
  for (int k = 0; k < 16; ++k) sum += as[threadIdx.y][k] * bs[k][threadIdx.x];
  __syncthreads(); // Barrier: wait for compute before overwriting SRAM
  ```
* **Viva Question You Must Be Ready to Answer:**
  > *"Why do we call `__syncthreads()` twice inside the tiled matrix multiplication loop?"*  
  > **Answer:** The first `__syncthreads()` ensures all 256 threads have finished loading their tile elements into shared memory before any thread begins computing partial dot products. The second `__syncthreads()` ensures all threads have finished computing from the current tile before any thread starts overwriting shared memory with the next phase's data.

---

### Stage 4: Multi-Device Scaling & The Amdahl Crossover Point
* **Lecture Reference:** `week5g_performance_scaling.pdf`, Slides 45–65; [`docs/report_template_rishabh_2GPU.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/report_template_rishabh_2GPU.md).
* **Project Files to Study:** [`src/gpu_multi.cu`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/gpu_multi.cu) (`MultiGpuRunner`).
* **Viva Question You Must Be Ready to Answer:**
  > *"Why did 2 GPUs achieve a $1.87\times$ speedup at $N=512$, but only a $1.26\times$ speedup at $N=2048$?"*  
  > **Answer:** In 1D row domain decomposition, Matrix $A$ is partitioned ($A_0, A_1 \in \mathbb{R}^{\frac{N}{2} \times N}$), but Matrix $B$ ($N \times N$) must be broadcast to both GPUs over the shared PCIe bus. Without hardware NVLink, duplicating $B$ across PCIe creates a communication bottleneck. At $N=512$, data transfers fit comfortably within PCIe bandwidth, achieving near-linear compute scaling ($93.7\%$). At $N=2048$, the PCIe broadcast overhead and host thread join latency act as an Amdahl sequential penalty, bounding multi-GPU efficiency to $\sim 63\%$.

---

## 12. Final Recommendations & Immediate Next Steps

1. **Keep the Separate Reports Intact:**
   Retain [`docs/report_template_rishabh_1GPU.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/report_template_rishabh_1GPU.md) and [`docs/report_template_rishabh_2GPU.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/report_template_rishabh_2GPU.md). They provide examiners with a clear progression from single-device optimization to multi-device distributed scaling.
2. **Implement the 10-Line CPU Loop Interchange ($ikj$):**
   Add `multiply_serial_ikj` to [`src/matmul.cpp`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/src/matmul.cpp). Demonstrating that swapping two lines of code reduces CPU runtime from $88\text{ seconds}$ to under $10\text{ seconds}$ directly addresses the core theme of Week 1 and Week 2 (*"Same math, same FLOPs, completely different cache behavior"*).
3. **Highlight the Compute Sanitizer & FP64 Oracle Evidence:**
   In your presentation slides, emphasize that your project achieved **zero race conditions, zero memory out-of-bounds, and zero barrier divergence errors** across 21 automated Compute Sanitizer checks, and that every speedup claim was validated against an independent double-precision FP64 reference oracle.
4. **Practice the 5-Minute Defense Script:**
   Use the presentation outline provided in Section 8 of [`docs/report_template_rishabh_2GPU.md`](file:///Users/rishabh/GitProjects/HPC_Revised_Capstone_Idea/docs/report_template_rishabh_2GPU.md). Focus on the **Communication-to-Computation Crossover Point** and the **Roofline shift from memory-bound to compute-bound execution**—these are the exact performance engineering insights that evaluators at IIT Bombay look for.
