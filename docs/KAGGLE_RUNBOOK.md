# Kaggle build, validation, benchmarks and profiling

Use the delivered `notebooks/Kaggle_HPC_Runbook.ipynb` for the complete sequence. This guide also provides the individual commands. Run all four variants in the same GPU session. The code uses one CUDA device, including when Kaggle allocates two GPUs.

## 1. Notebook and source setup

1. Import `Kaggle_HPC_Runbook.ipynb` into a private Kaggle Notebook.
2. Select **Settings > Accelerator > an available GPU**. Prefer a T4-class or newer GPU if available, because current Nsight Compute does not support Pascal/P100. GPU selection consumes your account quota.
3. Upload the delivered `hpc_source.zip` as a **private** Kaggle Dataset and attach it as notebook Input. The source repository is private, so an unauthenticated `git clone` command will fail. No GitHub token is required for the ZIP route.
4. Run the notebook extraction cell. It finds exactly one `hpc_source.zip` under `/kaggle/input`, validates archive paths and extracts into a fresh `/kaggle/working/HPC_Revised_Capstone_Idea`. `/kaggle/input` is read-only. Set the notebook's source path explicitly if you attached multiple archives.
5. If missing Python packages need installation, enable notebook Internet and run `%pip install -r /kaggle/working/HPC_Revised_Capstone_Idea/requirements.txt`. Avoid upgrading the system CUDA or GPU driver.

The supplied notebook sets a fresh run directory. For manual cells, initialize it once:

```python
from datetime import datetime, timezone
from pathlib import Path
import os

PROJECT = Path('/kaggle/working/HPC_Revised_Capstone_Idea')
RUN_ROOT = Path('/kaggle/working') / ('hpc-run-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
RUN_ROOT.mkdir(exist_ok=False)
os.environ['HPC_RUN_DIR'] = str(RUN_ROOT)
os.chdir(PROJECT)
print(PROJECT, RUN_ROOT)
```

Use Python `os.chdir` or `%cd` for a persistent notebook directory. `!cd` affects only its temporary shell. Put `%%bash` on the first line of each Bash cell. The following cells use `set -euo pipefail` so a failed command stops that cell.

## 2. Environment check

```bash
%%bash
set -euo pipefail
cd /kaggle/working/HPC_Revised_Capstone_Idea
python scripts/kaggle_run.py doctor \
  --output-dir "$HPC_RUN_DIR/preflight"
```

Inspect `doctor.json` and its saved command logs. Check the actual GPU, driver, compute capability, `nvcc`, host compiler, CMake/CTest, NumPy/Matplotlib, process CPU allowance and profiling tools. `nvidia-smi` alone does not prove that the CUDA compiler is available.

The build helper uses the detected GPU architecture rather than the laptop's architecture 86. CUDA 13 removed offline compilation for architectures below 7.5. A P100 therefore needs CUDA 12.9 or earlier, while a T4 supports current compilation targets. The helper reports incompatible combinations instead of pretending a CPU run is CUDA.

## 3. CUDA build and tests

```bash
%%bash
set -euo pipefail
cd /kaggle/working/HPC_Revised_Capstone_Idea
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
cd /kaggle/working/HPC_Revised_Capstone_Idea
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
cd /kaggle/working/HPC_Revised_Capstone_Idea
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
cd /kaggle/working/HPC_Revised_Capstone_Idea
python scripts/kaggle_run.py core \
  --output-dir "$HPC_RUN_DIR/core"
```

The core uses N=256,512,1024,2048, configured threads 1,2,4,8 within the process allocation, tile 16, seed 42, one warm-up and five trials. Fewer available CPU threads reduce the maximum 28 configurations. The helper regenerates plots from the validated raw CSV at `core/benchmark/benchmark.csv`.

Ratios must match inputs, precision, host/session and timing scope. CPU speedup is serial/OMP compute. GPU offload speedup is serial compute/transfer-inclusive operation. Tiling speedup is basic/tiled resident kernel. Median and IQR accompany runtime. Do not subtract separately sampled kernel and operation times and call the difference directly measured transfer time.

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
