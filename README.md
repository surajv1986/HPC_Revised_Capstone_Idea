# CPU and GPU optimisation of matrix multiplication

A C++17/OpenMP/CUDA capstone implementation based on the supplied `Matrix_Multiplication_HPC_Project.pptx`. It computes square row-major FP32 `C = A x B` and saves correctness, benchmark and profiler evidence.

The completion branch includes the four baseline implementations and a two-device tiled implementation. Start with the Windows CPU pilot, or import the matching Kaggle notebook and attach a freshly generated source package. The notebooks accept a ZIP or a dataset folder and show live progress during long CPU configurations.

- [Getting started in Word](getting_started.docx)
- [Single-device notebook](notebooks/Kaggle_HPC_Runbook.ipynb) and [two-device notebook](notebooks/Kaggle_HPC_Runbook_2GPU.ipynb)
- [Verification status](docs/IMPLEMENTATION_STATUS.md) and [Kaggle commands](docs/KAGGLE_RUNBOOK.md)
- [CPU locality and CUDA tile-size follow-up](docs/LOCALITY_AND_TILE_STUDY.md) covers loop order, cache blocking, per-thread timing, cache misses, memory latency and storage costs.
- [Final report](docs/Final_Capstone_Report.docx), [seven-minute presentation](docs/Final_Capstone_Presentation.pptx), and [presenter script](docs/Capstone_Presentation_Script.docx)
- [Original review](docs/REPOSITORY_REVIEW_2026-11-07.md) and [implementation plan](docs/IMPLEMENTATION_PLAN_2026-11-07.md)

| Version | Implementation | Current verification |
| --- | --- | --- |
| V0 | Serial C++, ijk dot products | Built and tested locally |
| V1 | OpenMP, static row ownership | Built and tested locally |
| V2 | Basic CUDA, one output per thread | Compiled and tested on a real GPU through WSL2 |
| V3 | CUDA shared-memory tiles, 16x16 | Compiled and tested on a real GPU, including partial tiles |
| V4 | Two-GPU tiled CUDA with disjoint output rows | Validated on two Tesla T4s in the [frozen core campaign](evidence/completion/README.md) |

On 29 October 2026, all four versions compiled and ran on the laptop's RTX 3050 Ti (4096 MiB), using Ubuntu 24.04 under WSL2, GCC 13.3 and a project-local CUDA 12.8.93 toolchain. All 13 CTests, 20 Python tests and 36 independent NumPy checks passed. The complete core grid passed 28 configurations and 140 measured trials, generating all five plots. Real Nsight Systems captures succeeded for both CUDA variants, including verification of exported kernel/copy events. Hardware-counter access and Compute Sanitizer instrumentation were restricted in this local environment; they remain explicit verification gaps. See [implementation status](docs/IMPLEMENTATION_STATUS.md).

The native Windows CPU build also works with GCC 15.1/OpenMP. The separate Kaggle verification passed 45 numerical checks on two Tesla T4s. The full core run produced 28 configurations and 140 trials. New sessions start with preflight to identify the assigned hardware and profiling permissions.

## Kaggle execution

Import [the Kaggle notebook](notebooks/Kaggle_HPC_Runbook.ipynb), attach the supplied source ZIP as a private Kaggle Input, select a GPU accelerator and run the cells in order. The notebook detects the actual GPU architecture, executes a real CUDA smoke test, builds/tests all four versions, validates outputs and runs benchmark/profiling stages. It records unavailable tools and denied permissions explicitly.

[Kaggle commands and profiling guide](docs/KAGGLE_RUNBOOK.md) contains the full command sequence, optional user-space Nsight setup, compatibility checks and output download instructions. [The PowerPoint runbook](artifacts/Kaggle_HPC_Run_and_Profile.pptx) provides copyable commands and the evidence each tool should produce.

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

Each GPU benchmark trial executes a resident multiplication and a separate transfer-inclusive multiplication. Each result is validated outside its timer. For two GPUs, the resident host makespan includes dispatch and completion across the active devices. Each device also has its own event duration. Subtracting their times is not a direct transfer measurement. CPU speedup uses serial compute/OMP compute; GPU offload speedup uses serial compute/GPU transfer-inclusive operation; tiling speedup uses basic kernel/tiled kernel. GFLOPS uses `2*N^3/(median_seconds*1e9)` with an explicit timing scope. CPU and GPU offload comparisons need the same host/session.

For focused profiling, `--profile-only --profile-scope kernel|operation` captures only the selected region using `cudaProfilerStart`/`cudaProfilerStop`. Setup/reference generation, warm-up and validation stay outside capture. Kernel scope uses resident inputs; operation scope includes H2D, one kernel, D2H and completion per repeat. Profiling writes **no benchmark timing rows**. See `scripts/profile_project.py` for commands and evidence classification.

## Three-member, one-month execution

| Member | Ownership |
| --- | --- |
| A | CPU implementations, build integration, thread scaling and CPU profiling |
| B | GPU toolchain, CUDA kernels, sanitizer and GPU profiling |
| C | Independent validation, benchmark pipeline, plots and report integration |

Use **week 1** for a working CPU pilot and real GPU execution, **week 2** for full correctness and code/configuration freeze, **week 3** for final measurements/profiling, and **week 4** for independent reproduction and report/demo. Keep the final few days for fixes. Dates assume 26 October 2026 kickoff and must be reconciled with the official deadline.

The [project overview](docs/PROJECT_OVERVIEW_AND_PROGRESSION.md), [team plan](docs/TEAM_PLAN.md), [early gap review](docs/GAPS_AND_FIXES.md), and [report template](docs/REPORT_TEMPLATE.md) describe earlier stages. Use the final report and retained campaign records above for the submission.
