# Project gaps and fixes

Initial review: **26 October 2026**; update: **29 October 2026**. The original PowerPoint is a proposal. All four kernels have now compiled and passed real GPU correctness tests locally through WSL2. Nsight Systems captures succeeded. Local counter permission and WSL sanitizer-debugger restrictions remain, as does live Kaggle execution. See [current verification evidence](IMPLEMENTATION_STATUS.md) and [the Kaggle runbook](KAGGLE_RUNBOOK.md). The exact grading rubric, final deadline and any required minimum speedup are still unverified.

| Priority | Gap or risk | Fix and owner | Checkpoint |
| --- | --- | --- | --- |
| Resolved locally | CUDA build originally had not been demonstrated | Real CUDA 12.8.93/GCC 13.3 build and both kernels now pass on the RTX 3050 Ti through Ubuntu 24.04/WSL2. Kaggle must establish its own compatible toolchain | Local gate passed 29 Oct |
| Critical | Four-version scope depends on GPU access | Try local GPU first; keep a Linux/Colab route. If both fail by day 7, obtain a documented CPU-only scope change from the supervisor | 1 Nov |
| High | Slide 26 describes a rubric that was not supplied | C obtains the official rubric, deadline, submission format and profiling requirements. General program advice about laptop use does not by itself approve dropping CUDA | First team meeting |
| High | A baseline may run but produce the wrong output | Exact 2x2/identity/zero/ones checks, mixed-sign random tests, full FP64 reference and independent NumPy verification; test nonmultiples of 16 | Before accepting timings |
| High | Unfair speedup from different machines or timing scopes | Collect CPU and GPU comparison baselines on the same host/session. Compare serial/OMP CPU compute, serial/GPU transfer-inclusive operation, and basic/tiled GPU kernel separately | Config freeze |
| High | Large FP64 reference can consume the budget | Runner prepares deterministic A/B once per size and computes one NumPy FP64 reference for reuse across variants. Generation/reference/validation stay outside measured regions | Pilot |
| High | Claimed benefit may disappear on repetition | Use warm-up and five trials, report median/IQR, repeat the campaign on another occasion, keep AC power and comparable thermal state. Investigate small-size launch/copy cost and CPU thread saturation | Week 1 pilot; week 3 final |
| High | Timing alone does not prove a memory bottleneck | B collects supported Nsight metrics, or A uses an available CPU profiler. Separate profiler/sanitizer runs from benchmark trials; explain evidence and permission limitations | Tool access by week 1; captures by week 3 |
| Medium | Near-zero outputs make a pure relative tolerance unreliable | Use the declared mixed test `abs(error) <= 1e-3 + 1e-3*abs(reference)`, finite checks, max absolute error and relative Frobenius error. Freeze after validating bounded input sizes; never loosen solely to pass a kernel bug | 8 Nov |
| Medium | Seed alone may produce different inputs with different libraries | C++ uses a specified integer RNG-to-FP32 conversion. Store input hash and input files, use those files for NumPy, and check hashes before aggregation | Implemented in starter |
| Medium | Requested OpenMP threads can differ from actual threads | Save the observed team size. Runner limits the configured sweep to allowed CPUs when known. Check physical cores/hybrid cores manually before interpreting efficiency | Pilot metadata |
| Medium | Fixed execution order and laptop heat can bias trials | Keep per-config raw rows, inspect order/variability, repeat the campaign in reverse order if a conclusion is marginal. Do not cherry-pick fastest samples | Week 3 |
| Medium | Raw files or matrix data may overwrite an earlier campaign | Use a new results directory for each campaign. Archive config, metadata, binary/source identity and all validation outputs alongside CSV | Every run |
| Medium | Team review and experiment freeze still need coordination | The private GitHub repository exists. A tags the reviewed experiment freeze and checks source identity in metadata; every member independently reproduces another member's work | Before final measurements |
| Medium | A naive strided serial baseline can inflate apparent GPU advantage | Describe its exact ijk implementation and matching CPU flags. Conclusions apply to these kernels, not to optimized BLAS or complete neural-network training. An optimized-library context measurement is optional after the core is complete | Report review |
| Medium | Matrix buffers alone understate memory use | At N=2048, A+B+C are 48 MiB, but a FP64 reference adds 32 MiB. NumPy conversions, runtime contexts and temporary buffers raise peak memory further. Record measured process/device usage separately | Final metadata |

## Abstract alignment (31 October 2026)

The submitted abstract (see README) was checked against the code. Items marked *needs a run* are implemented but have no saved evidence yet.

| Abstract claim | Where it is implemented | Status |
| --- | --- | --- |
| Serial, OpenMP rows, basic CUDA, tiled CUDA | `src/matmul.cpp`, `src/gpu.cu` | Done; verified 29 Oct on RTX 3050 Ti |
| Seeded N = 256 to 2,048; FP64 reference; manual fixtures, identities, boundary sizes, tolerances | `configs/core.json`, `src/main.cpp`, `scripts/validate.py` | Done |
| One warm-up and five timed trials | `configs/core.json` (`warmup: 1`, `repeats: 5`) | Done |
| CPU thread sweep 1 to 8 | `configs/core.json`; the runner drops counts above the CPU allowance | Needs a host with at least 8 cores: `scripts/slurm/cpu_sweep.sbatch` (branch `feature/slurm-cluster-runs`) |
| Separate kernel and transfer-inclusive GPU timing | `kernel_ms`, `operation_ms` | Done; pageable memory and `--fmad=false` must be stated in the report |
| perf for cache behaviour | `scripts/profile_project.py` (L1/LLC events added on branch `feature/roofline-analysis`) | Needs a run where perf is permitted (not WSL2) |
| Nsight Systems | `scripts/profile_project.py` | Done locally |
| Nsight Compute for memory bandwidth and occupancy | `scripts/profile_project.py` (DRAM/L2 byte metrics and details-page export on `feature/roofline-analysis`) | Needs a run: blocked by ERR_NVGPUCTRPERM on the laptop; use the cluster GPU job and confirm counter permission |
| Compute Sanitizer | `scripts/profile_project.py` | Needs a run: blocked by WDDM under WSL2; native Linux GPU required |
| Arithmetic intensity | `scripts/roofline.py` (branch `feature/roofline-analysis`) | Done (analytic); measured once Nsight Compute runs |
| Speed-up, parallel efficiency, GFLOPS, median and IQR | `scripts/plot_results.py` | Done |
| Raw benchmark data as a deliverable | `scripts/archive_results.py` into `evidence/` | Done; archive the final campaigns |
| Reproducible code | Codex runtime paths removed from `run_cpu.ps1`; deck builder marked optional | Done |

## Hardware and resource route

Kubernetes and multi-node execution are unnecessary for the shared-memory OpenMP and single-GPU CUDA design. One IIT Bombay cluster node is still useful: it provides the 8 cores the thread sweep needs and a native-Linux GPU for Nsight Compute and Compute Sanitizer (see the cluster runbook on branch `feature/slurm-cluster-runs`). Development can stay on the existing laptop. Native Windows CUDA compilation needs a supported Visual Studio C++ toolchain as well as the CUDA Toolkit; the available MSYS2 GCC CPU build is a separate toolchain. Follow NVIDIA's compiler compatibility table for the toolkit actually installed. Avoid mixing MinGW C++ objects with an MSVC CUDA build.

Colab can provide a fallback GPU runtime, but availability, runtime duration and device type vary. Save results before ending a session. Run all four variants in that same GPU session if reporting GPU offload speedup; laptop CPU timings divided by Colab GPU timings do not isolate offload performance.

## Sources checked

- [NVIDIA CUDA installation guide for Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html): toolkit and supported host compiler requirements.
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html): resource availability and usage limits are dynamic and GPU access is not guaranteed.
- [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html): memory, shared-memory race and synchronization checks.

