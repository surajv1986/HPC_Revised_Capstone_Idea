#!/usr/bin/env python3
"""Preflight, build and run the real four-kernel project on a GPU notebook host.

No accelerator model or CUDA architecture is assumed. This program never changes
the system CUDA toolkit or installs packages. Every invocation saves a fresh log
directory; all commands use argument arrays, not a shell.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("nvidia-smi", "nvcc", "g++", "cmake", "ctest", "compute-sanitizer", "nsys", "ncu", "perf")
TOOL_GLOBS = {
    "nvcc": ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda*/bin/nvcc"),
    "compute-sanitizer": ("/usr/local/cuda/bin/compute-sanitizer", "/usr/local/cuda*/compute-sanitizer/compute-sanitizer"),
    "ncu": ("/usr/local/cuda/bin/ncu", "/opt/nvidia/nsight-compute/*/ncu", "/usr/local/cuda*/NsightCompute*/ncu",
            "/kaggle/working/hpc-tools/ncu/ncu",
            "/kaggle/working/hpc-tools/ncu/*/ncu",
            "/kaggle/working/hpc-tools/ncu/opt/nvidia/nsight-compute/*/ncu"),
    "nsys": ("/usr/local/cuda/bin/nsys", "/opt/nvidia/nsight-systems/*/bin/nsys", "/opt/nvidia/nsight-systems/*/target-linux-x64/nsys",
             "/opt/nvidia/nsight-systems-cli/*/target-linux-x64/nsys",
             "/kaggle/working/hpc-tools/nsys/opt/nvidia/nsight-systems-cli/*/target-linux-x64/nsys"),
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_directory(requested: str | None, prefix: str) -> Path:
    path = Path(requested) if requested else ROOT / "results" / f"{prefix}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def discover_tool(name: str) -> str | None:
    tool = shutil.which(name)
    if tool:
        return str(Path(tool).resolve())
    if os.name != "nt":
        import glob
        for pattern in TOOL_GLOBS.get(name, ()):
            for match in sorted(glob.glob(pattern), reverse=True):
                if Path(match).is_file() and os.access(match, os.X_OK):
                    return str(Path(match).resolve())
    return None


def process_cpu_allowance() -> int:
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, count)


def classify_result(returncode: int | None, stdout: str, stderr: str) -> str:
    if returncode == 0:
        return "completed"
    text = (stdout + "\n" + stderr).lower()
    if ("failed to initialize wddm debugger interface" in text or
            "please run enabledebuggerinterface.bat" in text or
            ("device not supported" in text and "supported devices" in text)):
        return "unsupported_environment"
    markers = ("err_nvgpuctrperm", "permission denied", "operation not permitted",
               "no permission", "perf_event_paranoid", "insufficient privileges",
               "access to the nvidia gpu performance counters", "cap_perfmon")
    return "permission_denied" if any(marker in text for marker in markers) else "failed"


def run_logged(argv: list[str], directory: Path, stem: str, cwd: Path | None = None,
               timeout: int = 600) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    before = time.monotonic()
    stdout = stderr = ""
    code = None
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                                errors="replace", check=False, timeout=timeout)
        stdout, stderr, code = result.stdout, result.stderr, result.returncode
        status = classify_result(code, stdout, stderr)
    except subprocess.TimeoutExpired as exc:
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        stdout, stderr, status = decode(exc.stdout), decode(exc.stderr), "timed_out"
    except FileNotFoundError as exc:
        stderr, status = str(exc), "unavailable"
    except PermissionError as exc:
        stderr, status = str(exc), "permission_denied"
    (directory / f"{stem}.stdout.txt").write_text(stdout, encoding="utf-8")
    (directory / f"{stem}.stderr.txt").write_text(stderr, encoding="utf-8")
    record = {"argv": argv, "cwd": str(cwd.resolve()) if cwd else None, "started_utc": started,
              "finished_utc": utc_now(), "elapsed_seconds": time.monotonic() - before,
              "exit_code": code, "status": status, "timeout_seconds": timeout,
              "stdout": f"{stem}.stdout.txt", "stderr": f"{stem}.stderr.txt"}
    write_json(directory / f"{stem}.command.json", record)
    return record


def require_success(record: dict, logs: Path) -> None:
    if record["status"] != "completed":
        stderr = (logs / record["stderr"]).read_text(encoding="utf-8")
        raise RuntimeError(f"Command {record['status']} (exit {record['exit_code']}): {record['argv']}\n{stderr[-6000:]}")


def parse_compute_capability(value: str) -> str:
    value = value.strip()
    match = re.fullmatch(r"(\d{1,2})\.(\d)", value)
    if not match:
        raise ValueError(f"Unrecognised GPU compute capability {value!r}; use --cuda-arch NN after checking the real device")
    return str(int(match.group(1)) * 10 + int(match.group(2)))


def cuda_major(version: str) -> int | None:
    match = re.search(r"release\s+(\d+)\.", version)
    return int(match.group(1)) if match else None


def validate_architecture(architecture: str, toolkit_major: int | None, supported: set[str] | None = None) -> None:
    if not re.fullmatch(r"\d{2,3}", architecture):
        raise ValueError("CUDA architecture must be a detected numeric capability, e.g. the value shown by doctor")
    if toolkit_major is not None and toolkit_major >= 13 and int(architecture) < 75:
        raise ValueError("This GPU predates compute capability 7.5, which CUDA Toolkit 13+ cannot compile for. "
                         "A P100/Pascal session needs a compatible CUDA 12.x environment. Select a T4 or newer GPU "
                         "session instead when available; this helper will not replace Kaggle's system CUDA toolkit.")
    if supported and architecture not in supported:
        raise ValueError(f"nvcc does not list sm_{architecture} among its supported GPU targets: {sorted(supported)}")


def gpu_rows(text: str) -> list[dict]:
    rows = []
    for row in csv.reader(text.splitlines()):
        if len(row) == 6:
            index, uuid_value, name, capability, memory, driver = (cell.strip() for cell in row)
            rows.append({"index": index, "uuid": uuid_value, "name": name,
                         "compute_capability": capability, "memory_mib": memory, "driver_version": driver})
    return rows


def first_visible_gpu(rows: list[dict], visible: str | None) -> dict | None:
    if visible is None:
        return rows[0] if rows else None
    if visible.strip() == "":
        return None
    first = visible.split(",")[0].strip()
    if first == "-1":
        return None
    for row in rows:
        if first == row["index"] or row["uuid"].startswith(first):
            return row
    return None


def doctor(directory: Path, cpu_only: bool = False) -> dict:
    logs = directory / "logs"
    tools = {}
    for name in TOOLS:
        path = discover_tool(name)
        entry = {"path": path, "status": "available" if path else "unavailable"}
        if path:
            args = [path, "--version"] if name != "nvidia-smi" else [path]
            record = run_logged(args, logs, f"version-{name}", timeout=45)
            entry["version_command"] = record
            entry["version_text"] = (logs / record["stdout"]).read_text(encoding="utf-8").strip()
            if not entry["version_text"]:
                entry["version_text"] = (logs / record["stderr"]).read_text(encoding="utf-8").strip()
        tools[name] = entry
    packages = {}
    for name in ("numpy", "matplotlib"):
        try:
            packages[name] = {"status": "available", "version": importlib.metadata.version(name)}
        except importlib.metadata.PackageNotFoundError:
            packages[name] = {"status": "unavailable", "version": None}
    rows = []
    smi = tools["nvidia-smi"]["path"]
    if smi:
        query = run_logged([smi, "--query-gpu=index,uuid,name,compute_cap,memory.total,driver_version",
                            "--format=csv,noheader,nounits"], logs, "gpu-properties", timeout=45)
        if query["status"] == "completed":
            rows = gpu_rows((logs / query["stdout"]).read_text(encoding="utf-8"))
        run_logged([smi, "-q"], logs, "nvidia-smi-details", timeout=45)
    problems = []
    for name in ("g++", "cmake", "ctest"):
        if not tools[name]["path"]:
            problems.append(f"Required build tool unavailable: {name}")
        elif tools[name].get("version_command", {}).get("status") != "completed":
            problems.append(f"Required build tool could not execute successfully: {name}; inspect its version log")
    for name, value in packages.items():
        if value["status"] != "available":
            problems.append(f"Missing Python package {name}. Install this project's requirements.txt into the notebook Python environment.")
    if not cpu_only:
        for name in ("nvcc", "nvidia-smi"):
            if not tools[name]["path"]:
                problems.append(f"Required GPU tool unavailable: {name}; select a GPU session with CUDA Toolkit")
        if smi and tools["nvidia-smi"].get("version_command", {}).get("status") != "completed":
            problems.append("nvidia-smi cannot access a GPU in this session")
        if "CUDA_VISIBLE_DEVICES" in os.environ and os.environ["CUDA_VISIBLE_DEVICES"].strip() in ("", "-1"):
            problems.append("CUDA_VISIBLE_DEVICES is empty or -1, which disables CUDA devices")
    selected = first_visible_gpu(rows, os.environ.get("CUDA_VISIBLE_DEVICES"))
    architecture = None
    if selected:
        try:
            architecture = parse_compute_capability(selected["compute_capability"])
            if not cpu_only:
                validate_architecture(architecture, cuda_major(tools["nvcc"].get("version_text", "")))
        except ValueError as exc:
            if not cpu_only:
                problems.append(str(exc))
    result = {"schema_version": 1, "created_utc": utc_now(), "platform": platform.platform(),
              "python_executable": sys.executable, "python_version": sys.version,
              "logical_cpus": os.cpu_count(), "permitted_cpu_count": process_cpu_allowance(),
              "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "cpu_only": cpu_only,
              "tools": tools, "python_packages": packages, "gpus": rows,
              "selected_visible_gpu": selected, "detected_cuda_architecture": architecture,
              "ready_for_requested_build": not problems, "problems": problems,
              "profiling_note": "Tool presence does not establish counter access. Actual profiler/sanitizer commands must succeed.",
              "driver_note": "nvidia-smi's CUDA label describes driver support; nvcc --version identifies the compiler toolkit."}
    write_json(directory / "doctor.json", result)
    return result


GPU_PROBE = r'''#include <cuda_runtime.h>
#include <iostream>
int main() {
  cudaDeviceProp p{};
  cudaError_t e=cudaGetDeviceProperties(&p,0);
  if(e!=cudaSuccess) {std::cerr<<cudaGetErrorString(e)<<"\n"; return 2;}
  std::cout<<p.major<<"."<<p.minor<<" "<<p.name<<"\n";
}
'''
CUDA_SMOKE = r'''#include <cuda_runtime.h>
#include <iostream>
__global__ void add_one(int *x) {if(threadIdx.x==0) *x+=1;}
int main() {
  int *p=nullptr, x=41;
  auto ok=[](cudaError_t e) {if(e!=cudaSuccess) {std::cerr<<cudaGetErrorString(e)<<"\n"; return false;} return true;};
  if(!ok(cudaMalloc(&p,sizeof(int)))) return 2;
  bool good=ok(cudaMemcpy(p,&x,sizeof(int),cudaMemcpyHostToDevice));
  if(good) {add_one<<<1,1>>>(p); good=ok(cudaGetLastError()) && ok(cudaDeviceSynchronize());}
  if(good) good=ok(cudaMemcpy(&x,p,sizeof(int),cudaMemcpyDeviceToHost));
  good=ok(cudaFree(p)) && good;
  if(!good || x!=42) return 3;
  std::cout<<"Real CUDA kernel smoke test passed: 41 + 1 = "<<x<<"\n";
}
'''


def resolve_architecture(preflight: dict, directory: Path, requested: str | None) -> str:
    nvcc = preflight["tools"]["nvcc"]["path"]
    logs = directory / "logs"
    # Query CUDA-visible ordinal zero with the runtime itself. NVML/nvidia-smi
    # indexing can differ when CUDA_DEVICE_ORDER or visibility remaps devices.
    source = directory / "device_probe.cu"
    source.write_text(GPU_PROBE, encoding="utf-8")
    exe = directory / ("device_probe.exe" if os.name == "nt" else "device_probe")
    require_success(run_logged([nvcc, "-std=c++17", str(source), "-o", str(exe)], logs, "device-probe-compile"), logs)
    record = run_logged([str(exe)], logs, "device-probe-run")
    require_success(record, logs)
    first = (logs / record["stdout"]).read_text(encoding="utf-8").strip().split(maxsplit=1)[0]
    actual_architecture = parse_compute_capability(first)
    if requested and requested != actual_architecture:
        raise ValueError(f"Explicit --cuda-arch {requested} differs from CUDA-visible device capability {actual_architecture}; use the actual detected target")
    architecture = actual_architecture
    list_record = run_logged([nvcc, "--list-gpu-code"], logs, "nvcc-supported-targets")
    supported = set(re.findall(r"sm_(\d+)", (logs / list_record["stdout"]).read_text(encoding="utf-8"))) if list_record["status"] == "completed" else None
    validate_architecture(architecture, cuda_major(preflight["tools"]["nvcc"].get("version_text", "")), supported)
    return architecture


def build_project(source: Path, build: Path, directory: Path, cpu_only: bool, requested_arch: str | None) -> Path:
    preflight = doctor(directory / "preflight", cpu_only)
    if not preflight["ready_for_requested_build"]:
        raise RuntimeError("Preflight failed: " + "\n".join(preflight["problems"]))
    logs = directory / "logs"
    cmake = preflight["tools"]["cmake"]["path"]
    ctest = preflight["tools"]["ctest"]["path"]
    architecture = None
    configure = [cmake, "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DMATMUL_ENABLE_CUDA={'OFF' if cpu_only else 'ON'}"]
    if not cpu_only:
        architecture = resolve_architecture(preflight, directory, requested_arch)
        nvcc = preflight["tools"]["nvcc"]["path"]
        smoke_source = directory / "cuda_smoke.cu"
        smoke_source.write_text(CUDA_SMOKE, encoding="utf-8")
        smoke_exe = directory / ("cuda_smoke.exe" if os.name == "nt" else "cuda_smoke")
        require_success(run_logged([nvcc, "-std=c++17", f"-arch=sm_{architecture}", str(smoke_source), "-o", str(smoke_exe)], logs, "cuda-smoke-compile"), logs)
        require_success(run_logged([str(smoke_exe)], logs, "cuda-smoke-run"), logs)
        configure += [f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCMAKE_CUDA_ARCHITECTURES={architecture}"]
    require_success(run_logged(configure, logs, "cmake-configure", source, 300), logs)
    require_success(run_logged([cmake, "--build", str(build), "--config", "Release", "--parallel", str(min(4, process_cpu_allowance()))], logs, "cmake-build", source, 600), logs)
    require_success(run_logged([ctest, "--test-dir", str(build), "-C", "Release", "--output-on-failure"], logs, "ctest", source, 600), logs)
    binary = locate_binary(build)
    write_json(directory / "build_summary.json", {"status": "complete", "finished_utc": utc_now(),
               "source_root": str(source), "build_dir": str(build), "binary": str(binary),
               "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "cpu_only": cpu_only,
               "cuda_architecture": architecture, "cuda_smoke": "not_requested" if cpu_only else "passed",
               "ctest": "passed", "note": "Independent Python validation is the next separate required stage."})
    return binary


def locate_binary(build: Path) -> Path:
    for relative in ("matmul_bench", "matmul_bench.exe", "Release/matmul_bench.exe", "Release/matmul_bench"):
        candidate = build / relative
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(f"No matmul_bench executable in {build}; run the build stage first")


def run_validation(source: Path, binary: Path, directory: Path, cpu_only: bool) -> None:
    command = [sys.executable, str(source / "scripts" / "validate.py"), "--binary", str(binary),
               "--output-dir", str(directory / "checks"), "--threads", str(min(2, process_cpu_allowance()))]
    if not cpu_only:
        command += ["--include-cuda"]
    require_success(run_logged(command, directory / "logs", "independent-validation", source, 900), directory / "logs")


def run_campaign(source: Path, binary: Path, directory: Path, profile: str, cpu_only: bool,
                 max_threads: int | None, profile_dir: Path | None = None) -> None:
    command = [sys.executable, str(source / "scripts" / "run_benchmarks.py"), "--binary", str(binary),
               "--config", str(source / "configs" / f"{profile}.json"), "--output-dir", str(directory / "benchmark")]
    if not cpu_only:
        command += ["--include-cuda"]
    if max_threads is not None:
        command += ["--max-threads", str(max_threads)]
    logs = directory / "logs"
    require_success(run_logged(command, logs, f"{profile}-benchmarks", source, 7200), logs)
    require_success(run_logged([sys.executable, str(source / "scripts" / "plot_results.py"), "--input",
                               str(directory / "benchmark" / "benchmark.csv")], logs, f"{profile}-plots", source, 300), logs)
    roofline = [sys.executable, str(source / "scripts" / "roofline.py"), "--summary",
                str(directory / "benchmark" / "plots" / "summary.csv")]
    if profile_dir is not None and (profile_dir / "profile_summary.json").is_file():
        roofline += ["--profile-dir", str(profile_dir)]
    require_success(run_logged(roofline, logs, f"{profile}-roofline", source, 300), logs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("doctor", "build", "validate", "pilot", "core", "all"))
    parser.add_argument("--source-root", default=str(ROOT))
    parser.add_argument("--output-dir", help="Fresh evidence directory; existing paths are rejected")
    parser.add_argument("--build-dir", help="Defaults to SOURCE/build-kaggle")
    parser.add_argument("--binary", help="Use an existing binary for validate/pilot/core")
    parser.add_argument("--cuda-arch", help="Explicit numeric compute capability only if auto detection cannot determine it")
    parser.add_argument("--max-threads", type=int)
    parser.add_argument("--cpu-only", action="store_true", help="Explicitly omit GPU work; this does not complete the four-kernel project")
    args = parser.parse_args()
    directory = None
    try:
        source = Path(args.source_root).resolve()
        if not (source / "CMakeLists.txt").is_file():
            raise ValueError(f"Project CMakeLists.txt not found at {source}")
        if args.max_threads is not None and args.max_threads < 1:
            raise ValueError("--max-threads must be positive")
        directory = new_directory(args.output_dir, f"kaggle-{args.stage}")
        print(f"Evidence: {directory}", flush=True)
        build = Path(args.build_dir).resolve() if args.build_dir else source / "build-kaggle"
        write_json(directory / "stage.json", {"stage": args.stage, "status": "running", "started_utc": utc_now(),
                   "source_root": str(source), "build_dir": str(build), "cpu_only": args.cpu_only})
        if args.stage == "doctor":
            report = doctor(directory, args.cpu_only)
            print(json.dumps({key: report[key] for key in ("ready_for_requested_build", "permitted_cpu_count", "gpus", "problems")}, indent=2))
            if not report["ready_for_requested_build"]:
                raise RuntimeError("Requested toolchain is not ready; see doctor.json and logs")
        else:
            binary = Path(args.binary).resolve() if args.binary else None
            if args.stage in ("build", "all"):
                binary = build_project(source, build, directory / "build" if args.stage == "all" else directory,
                                       args.cpu_only, args.cuda_arch)
            elif binary is None:
                binary = locate_binary(build)
            if not binary.is_file():
                raise ValueError(f"Binary not found: {binary}")
            if args.stage in ("validate", "all"):
                run_validation(source, binary, directory / "validation" if args.stage == "all" else directory, args.cpu_only)
            if args.stage in ("pilot", "all"):
                run_campaign(source, binary, directory / "pilot" if args.stage == "all" else directory, "pilot", args.cpu_only, args.max_threads)
            if args.stage == "all":
                profile_command = [sys.executable, str(source / "scripts" / "profile_project.py"), "--binary", str(binary),
                                   "--output-dir", str(directory / "profiles"), "--tools", "auto"]
                if args.cpu_only:
                    profile_command += ["--cpu-only"]
                # Missing optional profiler access is reported as incomplete evidence, not a failed numerical campaign.
                require_success(run_logged(profile_command, directory / "logs", "profiles", source, 2400), directory / "logs")
            if args.stage in ("core", "all"):
                run_campaign(source, binary, directory / "core" if args.stage == "all" else directory, "core", args.cpu_only, args.max_threads,
                             directory / "profiles" if args.stage == "all" else None)
        write_json(directory / "stage.json", {"stage": args.stage, "status": "complete", "finished_utc": utc_now(),
                   "source_root": str(source), "build_dir": str(build), "cpu_only": args.cpu_only,
                   "limitation": "Profiler evidence must be reviewed separately; stage completion alone is not proof of a bottleneck."})
        print(f"{args.stage} complete: {directory}", flush=True)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        if directory:
            write_json(directory / "stage.json", {"stage": args.stage, "status": "failed", "finished_utc": utc_now(), "error": str(exc)})
        print(f"Kaggle stage failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
