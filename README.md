# CPU and GPU optimisation of matrix multiplication

A C++17/OpenMP/CUDA capstone implementation based on the supplied `Matrix_Multiplication_HPC_Project.pptx`. It computes square row-major FP32 `C = A x B` and saves correctness, benchmark and profiler evidence.

**Submitted title:** CPU and GPU Optimisation of Matrix Multiplication using OpenMP and CUDA

<details><summary>Submitted abstract (198 words)</summary>

Dense matrix multiplication is the core operation behind neural-network layers and much of scientific computing, and its speed depends on how well parallel execution reuses data in the memory hierarchy. This project implements the same FP32 matrix product C = A × B four ways: a serial C++ baseline, an OpenMP version that distributes output rows across CPU threads, a basic CUDA kernel with one thread per output element, and a shared-memory tiled CUDA kernel that reuses input tiles within each thread block. The arithmetic stays fixed at O(N³); only execution mapping and data reuse change. A common command-line harness generates seeded square matrices (N = 256 to 2,048) and validates every variant against an FP64 reference using manual fixtures, structured identities, boundary sizes and declared tolerances. Each configuration runs one warm-up and five timed trials, with CPU thread sweeps of 1 to 8 and separate kernel and transfer-inclusive GPU timing. Profiling with perf, Nsight Systems, Nsight Compute and Compute Sanitizer links runtime to cache behaviour, memory bandwidth, arithmetic intensity and occupancy. Results are reported as speed-up, parallel efficiency and GFLOPS, as median and interquartile range. Deliverables are reproducible code, raw benchmark data, plots and a concise technical report.

</details>

How each claim in the abstract maps to code, and what still needs a run, is tracked in [gaps and fixes](docs/GAPS_AND_FIXES.md#abstract-alignment-31-october-2026).

| Version | Implementation | Current verification |
| --- | --- | --- |
| V0 | Serial C++, ijk dot products | Built and tested locally |
| V1 | OpenMP, static row ownership | Built and tested locally |
| V2 | Basic CUDA, one output per thread | Compiled and tested on a real GPU through WSL2 |
| V3 | CUDA shared-memory tiles, 16x16 | Compiled and tested on a real GPU, including partial tiles |

On 29 October 2026, all four versions compiled and ran on the laptop's RTX 3050 Ti (4096 MiB), using Ubuntu 24.04 under WSL2, GCC 13.3 and a project-local CUDA 12.8.93 toolchain. All 13 CTests, 20 Python tests and 36 independent NumPy checks passed. The complete core grid passed 28 configurations and 140 measured trials, generating all five plots. Real Nsight Systems captures succeeded for both CUDA variants, including verification of exported kernel/copy events. Hardware-counter access and Compute Sanitizer instrumentation were restricted in this local environment; they remain explicit verification gaps. See [implementation status](docs/IMPLEMENTATION_STATUS.md).

The native Windows CPU build also works with GCC 15.1/OpenMP. A native Windows CUDA toolchain is separate from the tested WSL route. Live Kaggle execution must still verify its own compiler, GPU and profiler permissions.

## Kaggle execution

Import [the Kaggle notebook](notebooks/Kaggle_HPC_Runbook.ipynb), attach the supplied source ZIP as a private Kaggle Input, select a GPU accelerator and run the cells in order. The notebook detects the actual GPU architecture, executes a real CUDA smoke test, builds/tests all four versions, validates outputs and runs benchmark/profiling stages. It records unavailable tools and denied permissions explicitly.

[Kaggle commands and profiling guide](docs/KAGGLE_RUNBOOK.md) contains the full command sequence, optional user-space Nsight setup, compatibility checks and output download instructions. [The PowerPoint runbook](artifacts/Kaggle_HPC_Run_and_Profile.pptx) provides copyable commands and the evidence each tool should produce.

## IIT Bombay cluster (Slurm)

The 1-8 thread OpenMP sweep needs a node with at least 8 cores, and Nsight Compute / Compute Sanitizer need a native-Linux GPU driver. `scripts/slurm/submit.sh cpu|gpu --partition=<name>` runs the full campaign on the cluster; see the [cluster runbook](docs/CLUSTER_RUNBOOK.md).

## Start on this Windows laptop

From PowerShell in this project folder:

```powershell
.\scripts\run_cpu.ps1
```

This builds Release, runs CTest and Python checks, independently validates the CPU outputs against NumPy, executes the small CPU pilot and generates three plots. It creates a fresh timestamped directory under `results/` and prints its location. To name it explicitly:

```powershell
.\scripts\run_cpu.ps1 -RunDir results/my-first-run
```

The script discovers the local MSYS2 compiler, project-local CMake and bundled Python used during development. Dependencies downloaded for verification are confined to the ignored `.tools/python/` folder. It also supports a normal `.venv` or an explicit `-Python C:/path/to/python.exe`. It does not change system settings or install a CUDA Toolkit.

For a new checkout, install CMake and a C++17 compiler with OpenMP, create a Python environment and install `requirements.txt`. On native Windows, the CPU helper accepts MSYS2 GCC or a configured Visual Studio C++ environment. Native CUDA needs a supported Visual Studio compiler plus CUDA Toolkit; see [GPU setup and profiling](docs/GPU_AND_PROFILING.md).

## Portable build and individual commands

Use an optimized build. For single-config generators:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=OFF
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/validate.py --binary build/matmul_bench --output-dir results/validation-new
python scripts/run_benchmarks.py --binary build/matmul_bench --config configs/pilot.json --output-dir results/pilot-new
python scripts/plot_results.py --input results/pilot-new/benchmark.csv
```

On Windows use the `.exe` suffix. Visual Studio multi-config builds also need `--config Release`, `ctest -C Release`, and the executable usually lives in `build/Release/`. The runner can discover standard `build/` paths if `--binary` is omitted.

Example direct CLI run from the tested Windows CMake build:

```powershell
.\build-cmake\matmul_bench.exe --variant omp --n 256 --threads 4 --seed 42 --warmup 1 --repeats 5 --output-dir results/one-omp-run --save-inputs
.\build-cmake\matmul_bench.exe --variant serial --n 2 --input manual --output-dir results/manual-fixture --save-inputs
```

The fixture gives `[[19,22],[43,50]]`. Run `matmul_bench --help` for all options. Direct CLI runs overwrite their own named artifacts within the chosen directory. The Python runner protects campaigns by rejecting any existing output directory.

## Experiment scope and numerical acceptance

`configs/pilot.json` uses N=64,128,256, threads=1,2,4, one warm-up and three trials. It is a feasibility check. `configs/core.json` freezes N=256,512,1024,2048, threads=1,2,4,8, tile=16, one warm-up and **five measured trials**. Thread counts above the process allowance are excluded and recorded. A full core run can take considerably longer because the naive serial kernel is O(N^3).

```powershell
.\scripts\run_cpu.ps1 -Mode core
```

CPU-only core covers up to 20 configurations/100 trials. All four variants cover up to 28 configurations/140 trials. To include CUDA, build a real CUDA executable and pass `--include-cuda` explicitly to both Python validation and benchmark commands. A CPU build refuses GPU requests.

Random inputs are deterministic FP32 values in [-1,1). The C++ engine uses `mt19937`, takes its top 24 bits and maps with an exact power-of-two conversion. A hash includes N and both full inputs. The runner saves A/B, calculates one independent NumPy FP64 reference per input and reuses it across variants. Standalone CLI calls can also calculate a C++ FP64 reference.

Validation checks every element for finiteness and `abs(C-Cref) <= 1e-3 + 1e-3*abs(Cref)`. Exact fixtures use zero error in the independent checker. Tests include manual, identity, zero, ones and mixed-sign random inputs, with boundary dimensions 1,17,31,33,257. Each CLI warm-up and measured call validates its output outside the timer. The independent Python check verifies the saved final matrix. Any failure excludes that configuration from accepted benchmark evidence.

## Outputs and timing interpretation

Each campaign saves the configuration, hardware/environment metadata, source/binary hashes, per-configuration commands/logs, raw `benchmark.csv`, shared inputs/references, output matrices and validation records. Per-run matrix metadata states shape, dtype, row order and little-endian byte order. Read a saved output using `np.fromfile(path, dtype='<f4').reshape(n,n)`.

The plotting script creates `summary.csv` plus available runtime, CPU scaling, GPU timing, tiling speedup and error plots. It reports median, Q1/Q3 and IQR, and matches seed/input hash/tolerance before forming ratios. It accepts one campaign per input CSV. Keep campaigns from different hosts separate.

- CPU timing includes multiplication and OpenMP region completion.
- GPU kernel timing uses CUDA events on resident inputs.
- GPU operation timing includes H2D copies, a separate kernel launch, D2H copy and completion.
- Setup and reference preparation have separate metadata timings. Validation and file output stay outside compute timing.

Each GPU benchmark trial executes two kernels, one for each timing scope. Subtracting their times is not a direct transfer measurement. CPU speedup uses serial compute/OMP compute; GPU offload speedup uses serial compute/GPU transfer-inclusive operation; tiling speedup uses basic kernel/tiled kernel. GFLOPS uses `2*N^3/(median_seconds*1e9)` with an explicit timing scope. CPU and GPU offload comparisons need the same host/session.

For focused profiling, `--profile-only --profile-scope kernel|operation` captures only the selected region using `cudaProfilerStart`/`cudaProfilerStop`. Setup/reference generation, warm-up and validation stay outside capture. Kernel scope uses resident inputs; operation scope includes H2D, one kernel, D2H and completion per repeat. Profiling writes **no benchmark timing rows**. See `scripts/profile_project.py` for commands and evidence classification.

## Four-member, one-month execution

| Member | Ownership |
| --- | --- |
| A | CPU implementations, build integration, thread scaling and CPU profiling |
| B | GPU toolchain, CUDA kernels, sanitizer and GPU profiling |
| C | Independent validation, benchmark pipeline, plots and report integration |
| D | Cluster (Slurm) runs, Nsight Compute counters, arithmetic intensity/roofline and the committed raw-evidence archive |

Use **week 1** for a working CPU pilot and real GPU execution, **week 2** for full correctness and code/configuration freeze, **week 3** for final measurements/profiling, and **week 4** for independent reproduction and report/demo. Keep the final few days for fixes. Dates assume 26 October 2026 kickoff and must be reconciled with the official deadline.

Final campaigns are copied into `evidence/` with `scripts/archive_results.py`, so the raw benchmark data is part of the repository (see [evidence/README.md](evidence/README.md)).

Read [the detailed team plan](docs/TEAM_PLAN.md), [gaps and fixes](docs/GAPS_AND_FIXES.md), [GPU and profiling instructions](docs/GPU_AND_PROFILING.md), and [report template](docs/REPORT_TEMPLATE.md). The remaining submission work includes a live Kaggle campaign, any required restricted profiling/sanitizer evidence, the official rubric/deadline and the team's report/demo. Kubernetes, distributed execution and model training remain outside the proposed scope.
