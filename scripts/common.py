"""Shared, deliberately small helpers for reproducible matrix experiments."""
from __future__ import annotations

import csv
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import uuid

import numpy as np
from package_source import source_files

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("serial", "omp", "cuda-basic", "cuda-tiled", "cuda-multi")
LEGACY_CSV_FIELDS = (
    "variant", "n", "threads_requested", "threads_actual", "tile", "seed",
    "input_hash", "trial", "cpu_ms", "kernel_ms", "operation_ms", "setup_ms",
    "validation_passed", "max_abs_error", "relative_frobenius_error", "atol", "rtol",
)
DEVICE_FIELDS = ("resident_makespan_ms", "device0_kernel_ms", "device1_kernel_ms",
                 "active_device_count", "device_set_id")
CSV_FIELDS = LEGACY_CSV_FIELDS + DEVICE_FIELDS


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def new_output_dir(requested: str | Path | None, prefix: str) -> Path:
    path = (Path(requested) if requested else
            ROOT / "results" / f"{prefix}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}")
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def find_binary(requested: str | None) -> Path:
    if requested:
        path = Path(requested).resolve()
        if not path.is_file():
            raise ValueError(f"Benchmark binary does not exist: {path}")
        return path
    for relative in ("build/matmul_bench.exe", "build/matmul_bench",
                     "build/Release/matmul_bench.exe", "build/Release/matmul_bench"):
        path = ROOT / relative
        if path.is_file():
            return path.resolve()
    raise ValueError("No benchmark binary found. Build it first or pass --binary PATH.")


def permitted_cpus() -> int:
    """Respect process affinity and, on Linux, a common container CPU quota."""
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p,
                                                        ctypes.POINTER(ctypes.c_size_t),
                                                        ctypes.POINTER(ctypes.c_size_t)]
            process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel32.GetProcessAffinityMask(kernel32.GetCurrentProcess(),
                                               ctypes.byref(process_mask),
                                               ctypes.byref(system_mask)):
                count = min(count, int(process_mask.value).bit_count())
        except (AttributeError, OSError):
            pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def capture(command: list[str], directory: Path, stem: str) -> subprocess.CompletedProcess:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"{stem}.command.json", command)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    (directory / f"{stem}.stdout.txt").write_text(result.stdout, encoding="utf-8")
    (directory / f"{stem}.stderr.txt").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command exited {result.returncode}: {' '.join(command)}\n{detail}")
    return result


def source_digest() -> dict:
    """Identify local sources even when this folder has no Git repository."""
    digest = hashlib.sha256()
    manifest = {}
    for path in source_files(ROOT):
        relative = path.relative_to(ROOT).as_posix()
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[relative] = checksum
        digest.update(relative.encode("utf-8") + b"\0" + checksum.encode("ascii") + b"\n")
    return {"algorithm": "SHA256 of sorted path NUL file-SHA256 LF records",
            "sha256": digest.hexdigest(), "files": manifest}


def environment_metadata(binary: Path | None = None) -> dict:
    result = {
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "python": sys.version,
        "python_executable": sys.executable, "numpy_version": np.__version__,
        "logical_cpu_count": os.cpu_count(), "permitted_cpu_count": permitted_cpus(),
        "thread_environment": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "source_commit": None, "source_dirty": None,
        "source_tree": source_digest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest() if binary else None,
    }
    git = shutil.which("git")
    if git and (ROOT / ".git").exists():
        commit = subprocess.run([git, "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=False)
        if commit.returncode == 0:
            result["source_commit"] = commit.stdout.strip()
            status = subprocess.run([git, "-C", str(ROOT), "status", "--porcelain"],
                                    capture_output=True, text=True, check=False)
            result["source_dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    elif (ROOT / "source_manifest.json").is_file():
        package = json.loads((ROOT / "source_manifest.json").read_bytes())
        result["source_commit"] = package.get("source_commit")
        if package.get("files") == result["source_tree"]["files"]:
            result["source_dirty"] = package.get("packaged_files_dirty")
        else:
            result["source_dirty"] = True
    smi = shutil.which("nvidia-smi")
    if smi:
        gpu = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False)
        result["nvidia_smi"] = gpu.stdout.strip() if gpu.returncode == 0 else gpu.stderr.strip()
    return result


def prepare_reference(binary: Path, directory: Path, n: int, seed: int, input_kind: str) -> dict:
    capture([str(binary), "--prepare-only", "--n", str(n), "--seed", str(seed),
             "--input", input_kind, "--output-dir", str(directory)], directory, "prepare")
    manifest = json.loads((directory / "matrix.json").read_text(encoding="utf-8"))
    if manifest.get("shape") != [n, n] or not manifest.get("input_hash"):
        raise ValueError(f"Invalid input manifest: {directory / 'matrix.json'}")
    if manifest.get("dtype") != "float32" or manifest.get("order") != "C" or manifest.get("byte_order") != "little":
        raise ValueError("Expected little-endian row-major FP32 input matrices")
    a = read_matrix(directory / "A.f32", n, "<f4")
    b = read_matrix(directory / "B.f32", n, "<f4")
    # NumPy/BLAS is an independent FP64 implementation. This work is never timed as a kernel trial.
    reference = a.astype(np.float64) @ b.astype(np.float64)
    if not np.isfinite(reference).all():
        raise ValueError("Non-finite independent reference")
    reference_path = directory / "reference.f64"
    reference.astype("<f8", copy=False).tofile(reference_path)
    record = {"shape": [n, n], "dtype": "float64", "byte_order": "little", "order": "C",
              "input_hash": manifest["input_hash"], "seed": seed, "input": input_kind,
              "reference": "NumPy FP64 matmul", "numpy_version": np.__version__,
              "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
              "A_sha256": hashlib.sha256((directory / "A.f32").read_bytes()).hexdigest(),
              "B_sha256": hashlib.sha256((directory / "B.f32").read_bytes()).hexdigest()}
    write_json(directory / "reference.json", record)
    return {"path": reference_path, "array": reference, "input_hash": manifest["input_hash"]}


def read_matrix(path: Path, n: int, dtype: str) -> np.ndarray:
    expected = n * n * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"Incorrect matrix file size for {path}: expected {expected} bytes")
    return np.fromfile(path, dtype=dtype).reshape(n, n)


def check_output(directory: Path, n: int, reference: dict, atol: float, rtol: float,
                 exact: bool = False) -> dict:
    manifest = json.loads((directory / "matrix.json").read_text(encoding="utf-8"))
    if manifest.get("input_hash") != reference["input_hash"] or manifest.get("shape") != [n, n]:
        raise ValueError("Output and reference input identities differ")
    if manifest.get("dtype") != "float32" or manifest.get("order") != "C" or manifest.get("byte_order") != "little":
        raise ValueError("Expected little-endian row-major FP32 output matrix")
    actual = read_matrix(directory / "C.f32", n, "<f4").astype(np.float64)
    expected = reference["array"]
    finite = bool(np.isfinite(actual).all())
    delta = actual - expected
    max_abs = float(np.max(np.abs(delta))) if finite else None
    denominator = float(np.linalg.norm(expected))
    relative = float(np.linalg.norm(delta) / denominator) if finite and denominator else (0.0 if finite and not np.any(delta) else None)
    accepted = finite and bool(np.array_equal(actual, expected) if exact else
                               np.allclose(actual, expected, atol=atol, rtol=rtol))
    result = {"reference": "NumPy FP64 matmul", "input_hash": reference["input_hash"],
              "shape": [n, n], "atol": 0.0 if exact else atol, "rtol": 0.0 if exact else rtol,
              "exact": exact, "all_finite": finite, "validation_passed": accepted,
              "max_abs_error": max_abs, "relative_frobenius_error": relative}
    write_json(directory / "independent_validation.json", result)
    if not accepted:
        raise ValueError(f"Independent numerical validation failed: {directory}")
    return result


def read_trials(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        legacy = reader.fieldnames == list(LEGACY_CSV_FIELDS)
        if not legacy and reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(f"Unexpected benchmark CSV schema: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"No benchmark trials in {path}")
    for row in rows:
        if row["variant"] not in VARIANTS or row["validation_passed"].lower() != "true":
            raise ValueError("Unknown variant or failed numerical validation in benchmark CSV")
        if not row["input_hash"] or int(row["n"]) < 1 or int(row["trial"]) < 1:
            raise ValueError("Missing matrix identity, invalid dimension or trial number")
        for field in ("atol", "rtol", "max_abs_error", "relative_frobenius_error"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {field} in benchmark CSV")
        timing_fields = ("cpu_ms",) if row["variant"] in ("serial", "omp") else ("kernel_ms", "operation_ms")
        for field in timing_fields:
            value = float(row[field])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid positive timing {field} in benchmark CSV")
        if row["variant"] == "omp" and int(row["threads_actual"]) < 1:
            raise ValueError("OpenMP trials need a positive observed thread count")
        if not legacy and row["variant"].startswith("cuda-"):
            active = int(row["active_device_count"])
            expected = min(2, int(row["n"])) if row["variant"] == "cuda-multi" else 1
            if active != expected or not row["device_set_id"]:
                raise ValueError("GPU timing has missing or inconsistent device identity")
            durations = [row[name] for name in ("device0_kernel_ms", "device1_kernel_ms") if row[name]]
            if len(durations) != active:
                raise ValueError("GPU timing needs one event duration per active device")
            for duration in [row["resident_makespan_ms"], *durations]:
                if not math.isfinite(float(duration)) or float(duration) <= 0:
                    raise ValueError("Invalid GPU resident timing")
    return rows


def write_trials(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = CSV_FIELDS if any("resident_makespan_ms" in row for row in rows) else LEGACY_CSV_FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
