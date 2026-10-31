# CUDA build and evidence collection

GPU sources exist in `src/gpu.cu`; they need actual compilation and execution before submission. A CPU-only build deliberately rejects CUDA variants instead of simulating results.

## Native Windows route

Use a supported Visual Studio C++ compiler and CUDA Toolkit pair from [NVIDIA's Windows installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html). Start in that Visual Studio Developer PowerShell. MSYS2 GCC remains suitable for the separate CPU build.

Check `nvcc --version` and `nvidia-smi`, then configure a separate build directory using a supported generator, for example Ninja if installed:

```powershell
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
python scripts/validate.py --binary build-cuda/matmul_bench.exe --output-dir results/cuda-validation --include-cuda
python scripts/run_benchmarks.py --binary build-cuda/matmul_bench.exe --config configs/pilot.json --output-dir results/cuda-pilot --include-cuda
```

Architecture 86 matches the RTX 3050 Ti observed on this laptop. Select the appropriate architecture on another GPU. For a Visual Studio multi-config generator, build/test with `--config Release`/`-C Release` and use `build-cuda/Release/matmul_bench.exe`.

The driver version or the CUDA version displayed by `nvidia-smi` does not establish that `nvcc` is installed. This starter does not install a system CUDA Toolkit or Visual Studio.

## Linux / Colab fallback

Copy the source folder or a source zip into an active GPU runtime. For Colab use its notebook UI, choose a GPU runtime and check the tools before attempting a build. GPU allocation and installed tools vary; see the [Colab FAQ](https://research.google.com/colaboratory/faq.html). The following are shell commands to run in that runtime, from the uploaded project folder:

```bash
nvidia-smi
nvcc --version
cmake --version
g++ --version
python -m pip install -r requirements.txt
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON
cmake --build build-cuda --parallel 2
ctest --test-dir build-cuda --output-on-failure
python scripts/validate.py --binary build-cuda/matmul_bench --output-dir results/cuda-validation --include-cuda
python scripts/run_benchmarks.py --binary build-cuda/matmul_bench --config configs/pilot.json --output-dir results/cuda-pilot --include-cuda
python scripts/plot_results.py --input results/cuda-pilot/benchmark.csv
```

Install missing build tools through the runtime's supported package mechanism if needed. Save the complete result directory before a session ends. Collect the serial and OpenMP baselines in the **same runtime** as the CUDA results. CPU measurements from a different laptop cannot isolate a GPU offload speedup.

## Correctness and profiling commands

Run sanitizer checks on small cases with a CUDA build. Use new output paths if preserving earlier files; direct CLI runs overwrite their named artifacts. Example Linux paths below can be replaced with Windows `.exe` paths.

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 ./build-cuda/matmul_bench --variant cuda-tiled --n 33 --warmup 0 --repeats 1 --output-dir results/sanitize-memcheck
compute-sanitizer --tool racecheck --error-exitcode 99 ./build-cuda/matmul_bench --variant cuda-tiled --n 33 --warmup 0 --repeats 1 --output-dir results/sanitize-racecheck
compute-sanitizer --tool synccheck --error-exitcode 99 ./build-cuda/matmul_bench --variant cuda-tiled --n 33 --warmup 0 --repeats 1 --output-dir results/sanitize-synccheck
nsys profile -o results/tiled-timeline ./build-cuda/matmul_bench --variant cuda-tiled --n 1024 --warmup 1 --repeats 1 --output-dir results/profile-tiled-timeline
ncu --set basic -o results/tiled-counters ./build-cuda/matmul_bench --variant cuda-tiled --n 1024 --warmup 1 --repeats 1 --output-dir results/profile-tiled-counters
```

Repeat the relevant capture for `cuda-basic` and preserve commands/stdout/stderr. Driver security policy may restrict performance counters. If so, record that restriction and use available timeline/CPU profiling evidence; ask the supervisor if the rubric requires particular counters.

The harness launches twice per GPU trial: one execution for resident-input event timing, then a separate execution for transfer-inclusive timing. Profile captures will show those launches. The second run includes both H2D copies, kernel, D2H copy and completion. Both scopes exclude allocation and reference computation. The runtime difference between these scopes is **not a direct transfer-only measurement**.

On a Linux host where `perf` is supported and permitted:

```bash
perf stat -e cycles,instructions,cache-references,cache-misses ./build/matmul_bench --variant serial --n 1024 --warmup 1 --repeats 1 --output-dir results/profile-cpu
```

That process-level capture includes setup, FP64 reference and validation as well as multiplication. It is a feasibility check, not proof that cache misses belong to the FP32 kernel. For a kernel-specific diagnosis, use a sampling profiler and inspect the `multiply_serial`/`multiply_openmp` call stacks, or a dedicated isolated profiling harness. On Windows, use an available CPU sampling profiler and save its configuration/capture. Keep all instrumented runs separate from the final uninstrumented five-trial campaign.

[Compute Sanitizer documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) describes memory, race and synchronization checks. Use profiler observations to support explanations; a runtime alone does not measure cache traffic or occupancy.

## Arithmetic intensity and roofline

`scripts/profile_project.py` asks Nsight Compute for `dram__bytes_read.sum`, `dram__bytes_write.sum`, `lts__t_bytes.sum` and `gpu__time_duration.sum` alongside the SpeedOfLight, MemoryWorkloadAnalysis, Occupancy and LaunchStats sections, and exports the long-form details page in base units. `perf stat` now also requests L1 and last-level-cache load/miss events; events a CPU does not expose are reported as `<not supported>` rather than failing.

After `plot_results.py` has written `summary.csv`, run:

```bash
python3 scripts/roofline.py --summary results/<run>/plots/summary.csv \
  --profile-dir results/<profiles-run> \
  --peak-gflops <device FP32 peak> --peak-bandwidth-gbs <device memory bandwidth> --device "<GPU name>"
```

It writes `arithmetic_intensity.csv` and `roofline.png`. Analytic models (FP32, 2N^3 FLOPs):

| Model | Bytes moved | Intensity |
|---|---|---|
| compulsory (ideal reuse) | 12 N^2 | N/6 FLOP/byte |
| no reuse (serial, omp, cuda-basic without cache help) | 8 N^3 + 4 N^2 | ~0.25 FLOP/byte |
| tiled, tile T (cuda-tiled) | 8 T^2 ceil(N/T)^3 + 4 N^2 | ~T/4 = 4 FLOP/byte at T = 16 |

Measured DRAM and L2 intensities are added for the profiled N when an `ncu` export exists. The gap between the no-reuse model and the measured DRAM intensity of `cuda-basic` shows how much the L1/L2 caches already recover; the tiled kernel should sit near its modelled intensity. `--profile-dir` and the peaks are optional: without them the script still reports analytic intensities and achieved GFLOPS. `kaggle_run.py core`/`all` runs it automatically after plotting. Peaks must come from the specification of the GPU actually used (note that `--fmad=false` halves the attainable FP32 rate relative to the FMA peak).
