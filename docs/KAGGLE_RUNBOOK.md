# Kaggle build, validation, benchmarks and profiling

Use the single-device notebook for the four baseline variants or the two-device notebook to include collaborative tiled CUDA. Run each comparison in one session.

## 1. Select and verify the source

1. On your computer, check out `codex/capstone-completion`, run `git rev-parse HEAD` and create a package with `python scripts/package_source.py`. The command writes `artifacts/hpc_source.zip` and a SHA256 sidecar. To replace an older package, use `python scripts/package_source.py --force`.
2. Import the matching notebook from `notebooks/`. Select a GPU accelerator and attach the package as a private input. Kaggle may expose the expanded project files.
3. Run the notebook source cell. If it lists several candidates, set `SOURCE_INPUT` to the exact ZIP or the folder containing `source_manifest.json`. The cell verifies the files and creates fresh source and campaign directories under `/kaggle/working`.
4. Check the printed commit against your checkout and `packaged_files_dirty` against the expected source state. The campaign contains the manifest, `source_identity.json` and a portable source snapshot in `reproduction/`. Re-running setup creates a separate campaign.
5. Use the Python dependency check in the notebook. To install missing packages, run `%pip install -r requirements.txt` from the verified source directory.

The notebook executes the stages below. Use the Bash blocks if running stages manually in the same kernel. Put `%%bash` on the first line. Keep the same `HPC_RUN_DIR` and use fresh stage directories. For a two-device run add `--multi-gpu` to doctor, build, validate, pilot, core and the profile command.

### Rerun a notebook stage

Both notebooks automatically choose a fresh output folder when a stage cell runs again. Validation uses `validation`, then `validation-2`, `validation-3`, and so on. Preflight, build, pilot, profiling and core follow the same rule. Existing folders and failed attempts remain in the campaign.

The notebook saves the latest attempted paths in `stage_paths.json` before launching each command. Summary, plot and archive cells use those paths, including a failed latest attempt. For example, use `stage_directory("validation") / "checks/validation_summary.json"` and `stage_directory("core") / "benchmark"` in Python cells. `HPC_CORE_DIR` and `HPC_PROFILES_DIR` expose the current core and profiling directories to Bash. Re-executing the helper/preflight cell restores them from the index. Source setup starts a new campaign and clears the previous campaign's stage exports.

To apply this fix in an already running notebook, copy the updated helper/preflight cell and the subsequent stage, plot and archive cells from the matching local notebook. Execute the helper/preflight cell, then rerun the required stage with the current `RUN_ROOT` and `SOURCE_ROOT`. For a new session, import the updated notebook and upload a new source package as above.

Each archive execution creates a fresh ZIP, such as `hpc-run-ID.zip` and `hpc-run-ID-2.zip`, containing all retained attempts and the path index. It reports the latest wrapper and result statuses, plus the Python test outcome for the build. It includes the compiled binary when its hash matches the latest completed build. Download the newly printed ZIP after rerunning stages.

## 2. Environment check

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/kaggle_run.py doctor \
  --output-dir "$HPC_RUN_DIR/preflight"
```

Inspect `doctor.json` and its saved command logs. Check the actual GPU, driver, compute capability, `nvcc`, host compiler, CMake/CTest, NumPy/Matplotlib, process CPU allowance and profiling tools. `nvidia-smi` alone does not prove that the CUDA compiler is available.

The build helper uses the detected GPU architecture rather than the laptop's architecture 86. CUDA 13 removed offline compilation for architectures below 7.5. A P100 therefore needs CUDA 12.9 or earlier, while a T4 supports current compilation targets. The helper reports incompatible combinations instead of pretending a CPU run is CUDA.

## 3. CUDA build and tests

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/kaggle_run.py build \
  --output-dir "$HPC_RUN_DIR/build"
python -m unittest discover -s tests -p 'test_*.py' -v
```

This configures an optimized CUDA/OpenMP build under `build-kaggle`, records architecture and toolchain flags, compiles the real kernels and runs CTest. It does not install system packages. Fix failed compilation or correctness checks before collecting performance data.

For an already selected compatible architecture, the equivalent build commands are:

```bash
cmake -S . -B build-kaggle -DCMAKE_BUILD_TYPE=Release \
  -DMATMUL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-kaggle --parallel 2
ctest --test-dir build-kaggle --output-on-failure
```

`75` is an example for T4, not a universal setting. Prefer the helper's detection.

## 4. Independent validation and pilot

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/kaggle_run.py validate \
  --output-dir "$HPC_RUN_DIR/validation"
python scripts/kaggle_run.py pilot \
  --output-dir "$HPC_RUN_DIR/pilot"
```

The independent NumPy FP64 checks cover manual, identity, zero, ones and random inputs, including N=1,17,31,33,257. The pilot uses N=64,128,256 and three measured trials. It is an early feasibility check, not the final dataset.

## 5. Profiling campaign

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/profile_project.py \
  --binary build-kaggle/matmul_bench \
  --output-dir "$HPC_RUN_DIR/profiles" --tools all
```

The helper records exact arguments, versions, stdout, stderr, exit status and produced artifacts. Missing tools and denied permissions appear explicitly in its summary. An unavailable profiler is not a successful profile. Instrumented results never enter the final timing CSV. By default a partial environment report lets the notebook continue to its separate numerical campaign. Add `--strict` when every requested profiling tool must succeed; this returns nonzero for incomplete evidence. Unknown sanitizer failures and failed numerical validation always remain fatal.

| Tool | Purpose | Kaggle condition | Evidence |
| --- | --- | --- | --- |
| CUDA events / host clock | Resident kernel and complete offload timings | CUDA build/device must work | Validated raw CSV, medians and IQR |
| Nsight Systems (`nsys`) | Copy/launch timeline and idle gaps | CLI/CUPTI/driver tracing must be available | `.nsys-rep`, optional stats |
| Nsight Compute (`ncu`) | Kernel traffic, occupancy and throughput counters | Supported GPU and counter permission required | Counter report and exported details |
| Compute Sanitizer | Device memory, shared-memory races and barriers | Toolkit binary and instrumentation support required | Zero-error logs, exit codes |
| Linux `perf` | CPU sampling and hardware counters | Tool and `perf_event` permission required | Capture/log, explicitly process-scoped |
| `nvidia-smi` | Device/driver/memory state | Usually accessible with the GPU | Environment/sample log, not a kernel profiler |

### Nsight Systems: complete operation timeline

The special profile mode warms up and validates outside the capture range. `operation` captures H2D(A/B), one kernel, D2H(C) and completion per requested repeat.

```bash
mkdir -p "$HPC_RUN_DIR/manual-nsys"
nsys profile --sample=none --cpuctxsw=none --trace=cuda \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$HPC_RUN_DIR/manual-nsys/tiled" \
  ./build-kaggle/matmul_bench --variant cuda-tiled --n 1024 \
  --profile-only --profile-scope operation --warmup 1 --repeats 1 \
  --output-dir "$HPC_RUN_DIR/manual-nsys/tiled-output"
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
  "$HPC_RUN_DIR/manual-nsys/tiled.nsys-rep"
```

Repeat for `cuda-basic` in a new path. CPU sampling/context-switch tracing is disabled to avoid unnecessary container permission dependencies. An Nsight/CUPTI restriction may still prevent collection. Report naming/available stats reports can vary by tool version; use `nsys stats --help-reports` if a report name is unavailable.

### Nsight Compute: resident kernel counters

```bash
mkdir -p "$HPC_RUN_DIR/manual-ncu"
ncu --profile-from-start off --set basic \
  -o "$HPC_RUN_DIR/manual-ncu/tiled" \
  ./build-kaggle/matmul_bench --variant cuda-tiled --n 1024 \
  --profile-only --profile-scope kernel --warmup 1 --repeats 1 \
  --output-dir "$HPC_RUN_DIR/manual-ncu/tiled-output"
```

`kernel` captures only resident-input multiplication and completion. Allocation, initial input transfer, FP64 reference, warm-up and final download/check lie outside the range. `--set basic` is an initial capture; use `ncu --list-sets`, `--list-sections` and `--query-metrics` to choose available detailed counters for your hypothesis. Current tools may use different report suffixes. Preserve the actual file produced.

Nsight Compute may replay the kernel to collect metrics. One requested application launch therefore does not imply one device execution under the profiler. Compare final runtime using separate uninstrumented measurements.

### Compute Sanitizer: partial tiles

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 \
  ./build-kaggle/matmul_bench --variant cuda-tiled --n 33 \
  --warmup 0 --repeats 1 --output-dir "$HPC_RUN_DIR/memcheck"
compute-sanitizer --tool racecheck --error-exitcode 99 \
  ./build-kaggle/matmul_bench --variant cuda-tiled --n 33 \
  --warmup 0 --repeats 1 --output-dir "$HPC_RUN_DIR/racecheck"
compute-sanitizer --tool synccheck --error-exitcode 99 \
  ./build-kaggle/matmul_bench --variant cuda-tiled --n 33 \
  --warmup 0 --repeats 1 --output-dir "$HPC_RUN_DIR/synccheck"
```

The automated helper runs the applicable checks for both GPU variants. Do not infer race or barrier safety from timing alone.

### Optional CPU profiling

```bash
perf stat -e cycles,instructions,cache-references,cache-misses \
  ./build-kaggle/matmul_bench --variant serial --n 1024 \
  --warmup 1 --repeats 1 --output-dir "$HPC_RUN_DIR/perf-serial"
```

This is a **process-level** capture including reference and validation work. Use function-level sampling to attribute costs to `multiply_serial` or `multiply_openmp`, and never present whole-process cache misses as measured kernel-only traffic. Kaggle may deny `perf_event` access.

### Missing tools or denied counters

Check both PATH and common `/opt/nvidia` / `/usr/local/cuda*` installation directories. If a CLI is absent, NVIDIA supplies standalone Linux downloads. Use a compatible user-space package in a writable folder and put its executable on PATH when the environment permits it. Installing a CLI does not grant host GPU counter permissions. The helpers do not install tools or alter driver settings.

For example, this pinned Nsight Systems CLI package was downloaded, checksum-verified and its executable tested on local Ubuntu 24.04. With notebook Internet enabled, the following **optional** cell extracts it under Kaggle's writable area. Compatibility and tracing permissions in the actual Kaggle image still require a real test:

```bash
%%bash
set -euo pipefail
TOOLS=/kaggle/working/hpc-tools
BASE=https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64
PKG=NsightSystems-linux-cli-public-2026.5.1.161-3889610.deb
mkdir -p "$TOOLS/downloads"
curl -fL --retry 2 "$BASE/$PKG" -o "$TOOLS/downloads/nsys.deb"
CHECKSUM=61829db6392e5c293ada1319df86a97c3356bc810335a1975cb551fcfe3eca08
printf '%s  %s\n' "$CHECKSUM" "$TOOLS/downloads/nsys.deb" | sha256sum --check -
dpkg-deb -x "$TOOLS/downloads/nsys.deb" "$TOOLS/nsys"
```

The helper discovers `nsys` under this extraction layout, so no system install is needed. Rerun doctor/profile into **new** output paths after installation. For Nsight Compute use a compatible installed version or the official Linux package from [NVIDIA downloads](https://developer.nvidia.com/tools-overview/nsight-compute/get-started). Keep its bundled target binaries, sections and libraries together. A current compiler/GPU may require a newer profiler than an older CUDA 12.x bundle. Preserve the version and any compatibility failure in the evidence.

For `ERR_NVGPUCTRPERM`, save the error, record the restriction and collect available CUDA timing/timeline evidence. Do not try to change Kaggle's host driver, capabilities or security policy. If the capstone requires inaccessible counters, collect a clearly labeled separate profiler study on a permitted local/system GPU. Keep that study's measurements separate from Kaggle speedup ratios. `nvprof` is not the recommended modern route and CUDA 13 removes it.

## 6. Final uninstrumented benchmark

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/kaggle_run.py core \
  --output-dir "$HPC_RUN_DIR/core"
```

The validated campaign writes live progress to the cell and stage logs. The completed count in `core/benchmark/metadata.json` advances after all trials in each configuration. The core uses N=256,512,1024,2048, configured threads 1,2,4,8 within the process allocation, tile 16, seed 42, one warm-up and five trials. With four CPUs, the four-variant route runs 24 configurations and 120 measured trials. Adding dual-device CUDA gives 28 configurations and 140 trials. The helper regenerates plots from the validated raw CSV at `core/benchmark/benchmark.csv`.

Ratios must match inputs, precision, host/session and timing scope. CPU speedup is serial/OMP compute. GPU offload speedup is serial compute/transfer-inclusive operation. Tiling speedup is basic/tiled resident kernel. Median and IQR accompany runtime. Do not subtract separately sampled kernel and operation times and call the difference directly measured transfer time.

### Plot a completed core run

Use the `--output-dir` from the command that ran the benchmark. The following paths are relative to `HPC_RUN_DIR`.

| Benchmark command and output directory | Input for plotting |
| --- | --- |
| `kaggle_run.py core --multi-gpu` with `core-2gpu` | `core-2gpu/benchmark/benchmark.csv` |
| `kaggle_run.py core` with `core` (including the supplied notebook) | `core/benchmark/benchmark.csv` |
| `run_benchmarks.py` with `bench-2` | `bench-2/benchmark.csv` |

The `kaggle_run.py core` stage already makes the plots. To regenerate them after the guide’s `core-2gpu` command, run this Kaggle code cell.

```bash
%%bash
set -euo pipefail
cd "${HPC_SOURCE_DIR:-${HPC_SOURCE_ROOT:-$PWD}}"
python scripts/plot_results.py --input "$HPC_RUN_DIR/core-2gpu/benchmark/benchmark.csv"
```

The script writes `summary.csv` and the PNGs to `plots/` beside the input CSV. If the file is missing, run `!find "$HPC_RUN_DIR" -type f -name benchmark.csv -print` in a fresh notebook code cell. A CSV under `pilot-2gpu` contains pilot trials. If only pilot results appear, check the core cell’s output and its benchmark log before starting another run.

### Recover a retained run after notebook variables expire

If Bash reports `HPC_SOURCE_DIR: unbound variable`, it stopped before plotting. Recover the run directory from the benchmark's `Results:` line. For a direct run to `bench-2`, paste its absolute directory into the Python cell below.

```python
from pathlib import Path
import json, os

B = Path("/kaggle/working/hpc-run-YOUR-RUN-ID/bench-2")
for name in ("benchmark.csv", "metadata.json"):
    if not (B / name).is_file():
        raise FileNotFoundError(f"Restore the saved campaign first: {B / name}")
metadata = json.loads((B / "metadata.json").read_text())
PROJECT = Path(metadata["source_config"]).parent.parent
# If the recorded source is missing or old, select a verified completion source:
# PROJECT = Path("/kaggle/working/hpc-completion-analysis")
tools = ("plot_results.py", "report_results.py", "roofline.py")
if not all((PROJECT / "scripts" / tool).is_file() for tool in tools):
    raise RuntimeError("Select the verified codex/capstone-completion source folder")
os.environ.update(HPC_SOURCE_DIR=str(PROJECT), HPC_RUN_DIR=str(B.parent),
                  HPC_BENCH_DIR=str(B))
os.chdir(PROJECT)
print("Retained results:", B, "\nAnalysis source:", PROJECT)
```

The recorded `source_config` identifies the original source location; it does not restore that folder. Older feature packages may contain `plot_results.py` but lack `report_results.py` and `roofline.py`. Attach a current `codex/capstone-completion` source ZIP and verify/copy its source as in section 1, then set `PROJECT` to that printed source directory in the recovery cell. Keep `B` pointed at the retained results. This supplies all three analysis tools without rebuilding or rerunning the benchmark.

```bash
%%bash
set -euo pipefail
cd "$HPC_SOURCE_DIR"
python scripts/plot_results.py --input "$HPC_BENCH_DIR/benchmark.csv"
python scripts/report_results.py --input "$HPC_BENCH_DIR/benchmark.csv" \
  --metadata "$HPC_BENCH_DIR/metadata.json" --output "$HPC_BENCH_DIR/report.md"
python scripts/roofline.py --summary "$HPC_BENCH_DIR/plots/summary.csv" \
  --metadata "$HPC_BENCH_DIR/metadata.json" --output-dir "$HPC_BENCH_DIR/roofline"
```

If the run files disappeared with the session, restore the downloaded campaign ZIP or saved notebook outputs first; resetting variables cannot recreate them. Keep the original measurement metadata unchanged. The roofline command above uses modeled traffic; add `--profile-dir` only for an available matching profiler record. New analysis tools cannot supply missing timing scopes or validation evidence for an older run.

## 7. Evidence download

```python
import shutil
from IPython.display import FileLink, display
archive = shutil.make_archive(str(RUN_ROOT), 'zip', root_dir=RUN_ROOT)
display(FileLink(archive))
```

Download the archive and save a Kaggle notebook version with outputs. Check that it contains source/config identities, build/doctor logs, validation summaries, raw CSV, plots and profiler status/captures. If a large archive needs too much space, download the required stage folders separately. Stop the GPU session when finished.

## Authoritative references

- [NVIDIA Kaggle GPU setup](https://docs.nvidia.com/datascience/deployment/26.10/platforms/kaggle/index.html)
- [Nsight Systems focused profiling and CLI](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [Nsight Systems installation](https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html)
- [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
- [Nsight Compute GPU support](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/gpu-support.html)
- [GPU counter permission restrictions](https://developer.nvidia.com/ERR_NVGPUCTRPERM)
- [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)
- [CUDA 13 architecture changes](https://developer.nvidia.com/blog/whats-new-and-important-in-cuda-toolkit-13-0/)

Guidance checked 29 October 2026. The exact tools and privileges in a Kaggle session must be verified by the preflight and actual collection attempts.
