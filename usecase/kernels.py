"""Run one FP32 matrix product through matmul_bench, shared by the use cases in this folder.

Each call writes A and B as little-endian FP32 files, writes the FP64 reference of exactly those
FP32 values, runs the selected variant with --input file, and returns C plus the harness timings.
Intermediate binaries are deleted afterwards unless keep=True.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Build folders used by the project's scripts, CUDA-capable ones first.
BUILD_DIRS = ("build-slurm-gpu", "build-cuda", "build-kaggle", "build-slurm-cpu", "build-cmake", "build")
CPU_VARIANTS = ("serial", "omp")


def find_binary(requested: str | None) -> Path:
    if requested:
        candidates = [Path(requested)]
    else:
        candidates = [ROOT / folder / sub / name for folder in BUILD_DIRS for sub in ("", "Release")
                      for name in ("matmul_bench", "matmul_bench.exe")]
    for path in candidates:
        if path.is_file():
            usage = subprocess.run([str(path), "--help"], capture_output=True, text=True).stdout
            if "|file" not in usage:
                raise ValueError(f"{path} was built before --input file existed; rebuild it from this branch "
                                 f"(cmake --build {path.parent}) or pass --binary")
            return path.resolve()
    raise ValueError("matmul_bench not found in " + ", ".join(BUILD_DIRS) +
                     "; build the project first (see usecase/README.md) or pass --binary")


def cuda_available(binary: Path, scratch: Path) -> bool:
    probe = subprocess.run([str(binary), "--variant", "cuda-basic", "--n", "2", "--input", "manual", "--warmup", "0",
                            "--repeats", "1", "--output-dir", str(scratch / "cuda-probe")], capture_output=True, text=True)
    shutil.rmtree(scratch / "cuda-probe", ignore_errors=True)
    return probe.returncode == 0


def resolve_variants(spec: str, binary: Path, scratch: Path) -> list[str]:
    if spec != "auto":
        return spec.split(",")
    return list(CPU_VARIANTS) + (["cuda-basic", "cuda-tiled"] if cuda_available(binary, scratch) else [])


def multiply(binary: Path, variant: str, a: np.ndarray, b: np.ndarray, workdir: Path, *, threads: int,
             warmup: int, repeats: int, reference: np.ndarray | None = None, keep: bool = False,
             label: str = "") -> tuple[np.ndarray, dict]:
    """C = A x B on one variant; A and B are square N x N. Returns (C as float32, timing/validation record)."""
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError(f"Inputs must be square and equal: {a.shape}, {b.shape}")
    workdir.mkdir(parents=True, exist_ok=True)
    a32, b32 = a.astype("<f4"), b.astype("<f4")
    a32.tofile(workdir / "A.in.f32")
    b32.tofile(workdir / "B.in.f32")
    if reference is None:
        reference = a32.astype(np.float64) @ b32.astype(np.float64)
    reference.astype("<f8").tofile(workdir / "reference.f64")
    output = workdir / "out"
    command = [str(binary), "--variant", variant, "--n", str(n), "--threads", str(threads if variant == "omp" else 1),
               "--input", "file", "--a", str(workdir / "A.in.f32"), "--b", str(workdir / "B.in.f32"),
               "--reference", str(workdir / "reference.f64"), "--warmup", str(warmup), "--repeats", str(repeats),
               "--output-dir", str(output)]
    print(f"  {label:<14}{variant:<11} N={n:<5}", end="", flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode not in (0, 3):
        raise RuntimeError(f"matmul_bench failed ({result.returncode}): {result.stderr.strip()}")
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    with (output / "timings.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def median(field: str) -> float | None:
        values = [float(r[field]) for r in rows if r.get(field)]
        return float(np.median(values)) if values else None

    record = {"variant": variant, "n": n,
              "threads": int(rows[0]["threads_actual"]) if rows and rows[0]["threads_actual"] else 1,
              "validation_passed": summary["validation_passed"], "max_abs_error": summary["max_abs_error"],
              "cpu_ms": median("cpu_ms"), "kernel_ms": median("kernel_ms"), "operation_ms": median("operation_ms"),
              "trials": len(rows)}
    record["compute_ms"] = record["cpu_ms"] if variant in CPU_VARIANTS else record["kernel_ms"]
    print(f" {record['compute_ms']:10.2f} ms  valid={summary['validation_passed']}", flush=True)
    c = np.fromfile(output / "C.f32", dtype="<f4").reshape(n, n)
    if not keep:
        for path in [*workdir.rglob("*.f32"), *workdir.rglob("*.f64")]:
            path.unlink()
    return c, record


def add_speedups(records: list[dict], key: tuple[str, ...]) -> None:
    """speedup_vs_serial for records that share `key` fields with a serial record."""
    serial = {tuple(r.get(k) for k in key): r["compute_ms"] for r in records if r["variant"] == "serial"}
    for record in records:
        base = serial.get(tuple(record.get(k) for k in key))
        record["speedup_vs_serial"] = base / record["compute_ms"] if base else None
