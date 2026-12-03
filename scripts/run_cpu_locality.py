#!/usr/bin/env python3
"""Run a separate, measured CPU loop-order/cache-blocking study.

The standalone cpu_locality_bench contract differs from the historical CUDA
capstone harness. This runner never combines their trials. Each campaign saves
real cache sharing/topology, exact commands, individual worker durations, raw
accepted trials, independent NumPy output checks, summaries and source hashes.
"""
from __future__ import annotations

import argparse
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
import statistics
import struct
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_API_SOURCE = "https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-cache_relationship"
CORE_API_SOURCE = "https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-processor_relationship"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def groups_at(data: bytes, offset: int, count: int) -> list[dict]:
    groups = []
    for index in range(count):
        mask, group = struct.unpack_from("<QH", data, offset + index * 16)
        groups.append({"group": group, "mask_hex": hex(mask),
                       "logical_processors": [bit for bit in range(64) if mask & (1 << bit)]})
    return groups


def windows_topology() -> dict:
    """Decode documented 64-bit Windows cache/core relationships, with sharing masks."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return {"status": "unavailable", "reason": "The decoder requires a 64-bit Python process"}
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = kernel.GetLogicalProcessorInformationEx
    function.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
    function.restype = ctypes.c_int
    length = ctypes.c_uint32()
    function(0xFFFF, None, ctypes.byref(length))
    if not length.value:
        return {"status": "unavailable", "winerror": ctypes.get_last_error()}
    buffer = ctypes.create_string_buffer(length.value)
    if not function(0xFFFF, buffer, ctypes.byref(length)):
        return {"status": "unavailable", "winerror": ctypes.get_last_error()}
    raw = buffer.raw[:length.value]
    offset = 0
    cores, caches = [], []
    while offset < len(raw):
        relation, size = struct.unpack_from("<II", raw, offset)
        if size < 8 or offset + size > len(raw):
            raise ValueError("Malformed Windows topology record")
        payload = offset + 8
        if relation == 0:  # RelationProcessorCore, GROUP_AFFINITY begins at byte 24.
            flags, efficiency = struct.unpack_from("BB", raw, payload)
            group_count = struct.unpack_from("<H", raw, payload + 22)[0]
            cores.append({"smt": bool(flags & 1), "efficiency_class": efficiency,
                          "groups": groups_at(raw, payload + 24, group_count)})
        elif relation == 2:  # RelationCache, GROUP_AFFINITY begins at byte 32.
            level, associativity, line, capacity, cache_type = struct.unpack_from("<BBHII", raw, payload)
            group_count = struct.unpack_from("<H", raw, payload + 30)[0] or 1
            caches.append({"level": level, "type": {0: "unified", 1: "instruction", 2: "data", 3: "trace"}.get(cache_type, str(cache_type)),
                           "capacity_bytes": capacity, "line_size_bytes": line,
                           "associativity": associativity, "groups": groups_at(raw, payload + 32, group_count)})
        offset += size
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    affinity = None
    if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(system)):
        affinity = {"process_mask_hex": hex(process.value), "system_mask_hex": hex(system.value),
                    "permitted_logical_processors": [i for i in range(64) if process.value & (1 << i)]}
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        identifier = winreg.QueryValueEx(key, "Identifier")[0]
    return {"status": "observed", "api": "GetLogicalProcessorInformationEx(RelationAll)",
            "model": model, "identifier": identifier, "physical_core_count": len(cores),
            "cores": cores, "caches": caches, "affinity": affinity,
            "documentation": [CACHE_API_SOURCE, CORE_API_SOURCE],
            "sharing_note": "Each cache record applies to its logical-processor mask, not an independent cache per listed logical CPU."}


def linux_topology() -> dict:
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")), platform.processor())
    records = {}
    for directory in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        try:
            record = {key: (directory / filename).read_text().strip() for key, filename in
                      (("level", "level"), ("type", "type"), ("size", "size"),
                       ("line_size_bytes", "coherency_line_size"), ("shared_cpu_list", "shared_cpu_list"))}
            key = (record["level"], record["type"], record["shared_cpu_list"])
            records[key] = record
        except OSError:
            continue
    return {"status": "observed", "model": model, "api": "Linux sysfs/procfs", "caches": list(records.values()),
            "permitted_logical_processors": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))}


def darwin_topology() -> dict:
    brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False).stdout.strip() or platform.processor()
    l1d = subprocess.run(["sysctl", "-n", "hw.l1dcachesize"], capture_output=True, text=True, check=False).stdout.strip()
    l2 = subprocess.run(["sysctl", "-n", "hw.l2cachesize"], capture_output=True, text=True, check=False).stdout.strip()
    cores = os.cpu_count() or 1
    caches = []
    if l1d and l1d.isdigit():
        caches.append({"level": "1", "type": "Data", "size": f"{int(l1d)//1024}K", "line_size_bytes": "64"})
    if l2 and l2.isdigit():
        caches.append({"level": "2", "type": "Unified", "size": f"{int(l2)//1024}K", "line_size_bytes": "64"})
    return {"status": "observed", "model": brand, "api": "macOS sysctl", "caches": caches,
            "permitted_logical_processors": list(range(cores))}


def machine_inventory() -> dict:
    result = {"recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "platform": platform.platform(),
              "machine": platform.machine(), "python": sys.version, "numpy": np.__version__,
              "logical_cpu_count": os.cpu_count(),
              "thread_environment": {name: os.environ.get(name) for name in
                  ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY",
                   "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
              "counter_tools_detected": {name: shutil.which(name) for name in
                  ("perf", "vtune", "pcm", "likwid-perfctr", "wpr", "xperf")},
              "counter_evidence": {"status": "not_collected", "note": "No hardware-counter sample is inferred from runtime or cache capacity. Tool presence does not imply permission."}}
    try:
        if os.name == "nt":
            result["topology"] = windows_topology()
        elif sys.platform == "darwin":
            result["topology"] = darwin_topology()
        else:
            result["topology"] = linux_topology()
    except (OSError, ValueError, AttributeError) as error:
        result["topology"] = {"status": "unavailable", "reason": str(error)}
    if os.name == "nt":
        class PowerStatus(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_uint32), ("BatteryFullLifeTime", ctypes.c_uint32)]
        status = PowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            result["power"] = {"ac_line_status": status.ACLineStatus, "battery_percent": status.BatteryLifePercent,
                               "battery_saver": bool(status.SystemStatusFlag)}
        command = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, check=False)
        result["active_power_scheme"] = {"returncode": command.returncode, "stdout": command.stdout.strip(), "stderr": command.stderr.strip()}
    elif shutil.which("perf"):
        probe = subprocess.run(["perf", "stat", "-e", "cycles,instructions,cache-misses", "--", "true"],
                               capture_output=True, text=True, check=False)
        result["counter_permission_probe"] = {"command": ["perf", "stat", "-e", "cycles,instructions,cache-misses", "--", "true"],
                                              "returncode": probe.returncode, "stdout": probe.stdout, "stderr": probe.stderr,
                                              "note": "Probe only; no benchmark counter claim"}
    return result


def set_cpu_affinity(cpus: list[int] | None) -> dict:
    if cpus is None:
        return {"requested_logical_processors": None, "policy": "OS scheduling; affinity unchanged"}
    if not cpus or len(set(cpus)) != len(cpus) or any(cpu < 0 for cpu in cpus):
        raise ValueError("CPU affinity needs distinct nonnegative processor IDs")
    if os.name == "nt":
        if max(cpus) >= 64:
            raise ValueError("Windows explicit affinity supports processor group 0 IDs below 64")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel.GetCurrentProcess()
        kernel.GetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))
        previous, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(process, ctypes.byref(previous), ctypes.byref(system)):
            raise OSError(ctypes.get_last_error(), "Cannot read process affinity")
        mask = sum(1 << cpu for cpu in cpus)
        if mask & ~previous.value:
            raise ValueError("Requested CPUs exceed the existing process allowance")
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(process, mask):
            raise OSError(ctypes.get_last_error(), "Cannot set requested process affinity")
        return {"requested_logical_processors": cpus, "previous_mask_hex": hex(previous.value), "applied_mask_hex": hex(mask),
                "policy": "Process affinity inherited by child benchmarks; no fixed thread-ID-to-CPU mapping"}
    if not hasattr(os, "sched_setaffinity"):
        return {"requested_logical_processors": cpus,
                "policy": "macOS Darwin does not support thread affinity; OS scheduling used"}
    previous = sorted(os.sched_getaffinity(0))
    if not set(cpus).issubset(previous):
        raise ValueError("Requested CPUs exceed the existing process allowance")
    os.sched_setaffinity(0, cpus)
    return {"requested_logical_processors": cpus, "previous_logical_processors": previous,
            "policy": "Process affinity inherited by child benchmarks; no fixed thread-ID-to-CPU mapping"}


def source_identity() -> dict:
    files = {}
    relatives = {"CMakeLists.txt", "scripts/run_cpu_locality.py", "src/matmul.cpp", "include/matmul.hpp"}
    for directory in ("src", "include", "tests"):
        relatives.update(path.relative_to(ROOT).as_posix() for path in (ROOT / directory).glob("*cpu_locality*") if path.is_file())
    for relative in sorted(relatives):
        path = ROOT / relative
        if path.is_file():
            files[relative] = sha256(path)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
    return {"commit": commit.stdout.strip() if not commit.returncode else None,
            "working_tree_dirty": bool(dirty.stdout.strip()) if not dirty.returncode else None,
            "files": files, "identity_note": "Recorded file hashes identify this standalone study even while documentation work is uncommitted."}


def build_identity(binary: Path) -> dict:
    build = binary.parent
    cache = build / "CMakeCache.txt"
    selected = {}
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("CMAKE_BUILD_TYPE:", "CMAKE_CXX_COMPILER:", "CMAKE_CXX_FLAGS:", "CMAKE_CXX_FLAGS_RELEASE:", "CMAKE_GENERATOR:")):
                key, value = line.split("=", 1)
                selected[key] = value
    flags = {}
    for target in ("cpu_locality_core", "cpu_locality_bench", "matmul_core"):
        path = build / "CMakeFiles" / (target + ".dir") / "flags.make"
        if path.is_file():
            flags[target] = {"path": str(path), "sha256": sha256(path),
                             "content": path.read_text(encoding="utf-8", errors="replace")}
    return {"cmake_cache_selected": selected, "generated_flags": flags,
            "note": "Generated target flags are recorded in addition to the build-type label. No optimized-BLAS comparison is implied."}


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_artifacts(directory: Path, repeats: int) -> tuple[list[dict], list[dict], dict]:
    with (directory / "timings.csv").open(newline="", encoding="utf-8") as stream:
        trials = list(csv.DictReader(stream))
    with (directory / "per_thread.csv").open(newline="", encoding="utf-8") as stream:
        workers = list(csv.DictReader(stream))
    metadata = json.loads((directory / "metadata.json").read_text())
    validation = json.loads((directory / "validation.json").read_text())
    if metadata.get("status") != "complete" or metadata.get("trial_count") != repeats or validation.get("passed") is not True:
        raise ValueError("Standalone campaign metadata/validation is incomplete or rejected")
    if sorted(int(row["trial"]) for row in trials) != list(range(1, repeats + 1)):
        raise ValueError("Timing sequence must contain every trial exactly once")
    if len({row["threads_actual"] for row in trials}) != 1:
        raise ValueError("Observed thread count changed within a configuration")
    if any(int(worker["trial"]) not in range(1, repeats + 1) for worker in workers):
        raise ValueError("Unexpected per-thread trial record")
    for row in trials:
        value = float(row["compute_ms"])
        if row["validation_passed"].lower() != "true" or not math.isfinite(value) or value <= 0:
            raise ValueError("Rejected or nonfinite compute trial")
        records = [worker for worker in workers if int(worker["trial"]) == int(row["trial"])]
        actual = int(row["threads_actual"])
        if sorted(int(worker["thread_id"]) for worker in records) != list(range(actual)):
            raise ValueError("Each trial requires one duration per actual worker")
        if sum(int(worker["rows"]) for worker in records) != int(row["n"]):
            raise ValueError("Worker rows do not cover the matrix")
        intervals = sorted((int(worker["row_begin"]), int(worker["row_end"])) for worker in records)
        if intervals[0][0] != 0 or intervals[-1][1] != int(row["n"]) or any(left[1] != right[0] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("Worker ownership overlaps or leaves row gaps")
        for worker in records:
            duration = float(worker["duration_ms"])
            if int(worker["threads_actual"]) != actual or not math.isfinite(duration) or duration < 0 or int(worker["row_end"]) - int(worker["row_begin"]) != int(worker["rows"]):
                raise ValueError("Invalid worker duration or row interval")
    return trials, workers, metadata


def independent_check(directory: Path, n: int, references: dict, atol=0.001, rtol=0.001) -> dict:
    a, b, c = (np.fromfile(directory / f"{name}.f32", dtype="<f4") for name in "ABC")
    if any(matrix.size != n * n for matrix in (a, b, c)):
        raise ValueError("Standalone matrix output size mismatch")
    input_key = (sha256(directory / "A.f32"), sha256(directory / "B.f32"), n)
    if input_key not in references:
        references[input_key] = a.reshape(n, n).astype(np.float64) @ b.reshape(n, n).astype(np.float64)
    reference = references[input_key]
    actual = c.reshape(n, n)
    difference = actual.astype(np.float64) - reference
    absolute = np.abs(difference)
    passed = bool(np.isfinite(actual).all() and np.isfinite(reference).all() and
                  (absolute <= atol + rtol * np.abs(reference)).all())
    record = {"passed": passed, "reference": "NumPy FP64 full matrix multiplication", "shape": [n, n],
              "atol": atol, "rtol": rtol, "max_abs_error": float(absolute.max()),
              "relative_frobenius_error": float(np.linalg.norm(difference) / max(np.linalg.norm(reference), np.finfo(np.float64).tiny)),
              "A_sha256": input_key[0], "B_sha256": input_key[1], "C_sha256": sha256(directory / "C.f32")}
    if not passed:
        raise ValueError(f"Independent numerical validation failed: {directory}")
    return record


def summarise(trials: list[dict], workers: list[dict]) -> list[dict]:
    groups = {}
    for row in trials:
        key = tuple(row[key] for key in ("sweep", "mode", "variant", "n", "block", "threads_requested", "threads_actual", "input_hash"))
        groups.setdefault(key, []).append(row)
    output = []
    for key, values in groups.items():
        config = dict(zip(("sweep", "mode", "variant", "n", "block", "threads_requested", "threads_actual", "input_hash"), key))
        times = [float(row["compute_ms"]) for row in values]
        q1, median, q3 = np.quantile(times, [.25, .5, .75])
        max_ratios = []
        for row in values:
            durations = [float(worker["duration_ms"]) for worker in workers if
                         worker["configuration"] == row["configuration"] and worker["trial"] == row["trial"] and int(worker["rows"]) > 0]
            if durations and min(durations) > 0:
                max_ratios.append(max(durations) / min(durations))
        output.append({**config, "trial_count": len(times), "median_ms": float(median), "q1_ms": float(q1), "q3_ms": float(q3),
                       "iqr_ms": float(q3 - q1), "min_ms": min(times), "max_ms": max(times),
                       "gflops": 2 * int(config["n"]) ** 3 / (float(median) * 1e6),
                       "median_worker_max_over_min": statistics.median(max_ratios) if max_ratios else "",
                       "timing_scope": "host kernel/team setup through completion; validation/reference/output excluded"})
    return output


def execute(args) -> Path:
    binary, output, evidence = Path(args.binary).resolve(), Path(args.output_dir).resolve(), Path(args.evidence_dir).resolve()
    if not binary.is_file() or output.exists() or evidence.exists():
        raise ValueError("Use an existing standalone binary and new output/evidence directories")
    if any(n < 1 for n in args.sizes + args.blocks + args.threads) or args.repeats < 1 or args.warmup < 0:
        raise ValueError("Sizes/blocks/threads/repeats must be positive and warmup nonnegative")
    if any(len(set(values)) != len(values) for values in (args.sizes, args.blocks, args.threads)):
        raise ValueError("Duplicate size/block/thread settings are not separate configurations")
    output.mkdir(parents=True); evidence.mkdir(parents=True)
    affinity = set_cpu_affinity(args.cpu_list)
    inventory = machine_inventory()
    inventory["measurement_affinity"] = affinity
    identity = source_identity()
    config = {"sizes": args.sizes, "blocks": args.blocks, "threads": args.threads, "repeats": args.repeats,
              "warmup": args.warmup, "seed": args.seed, "sweeps": args.sweeps,
              "order": "forward first, reversed configuration order second; no simultaneous measurement jobs",
              "affinity": affinity,
              "precision": "FP32 input/output; FP64 validation; no fast-math or reassociation requested"}
    state = {"status": "running", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
             "binary": str(binary), "binary_sha256": sha256(binary), "source": identity,
             "completed_configurations": 0, "config": config}
    build = build_identity(binary)
    for folder in (output, evidence):
        write_json(folder / "inventory.json", inventory); write_json(folder / "config.json", config)
        write_json(folder / "build.json", build)
        write_json(folder / "campaign.json", state)
    configurations = []
    for n in args.sizes:
        for variant, block in [("ijk", 0), ("ikj", 0), *[("blocked", block) for block in args.blocks]]:
            configurations.append((n, "serial", variant, block, 1))
            configurations.extend((n, "omp", variant, block, p) for p in args.threads)
    all_trials, all_workers, independent, references, commands, input_identity = [], [], [], {}, [], {}
    try:
        for sweep in range(1, args.sweeps + 1):
            configs = configurations if sweep % 2 else list(reversed(configurations))
            for n, mode, variant, block, threads in configs:
                name = f"s{sweep}-n{n}-{mode}-{variant}-b{block}-p{threads}"
                directory = output / "runs" / name
                command = [str(binary), "--mode", mode, "--variant", variant, "--n", str(n),
                           "--threads", str(threads), "--block", str(block or 32), "--warmup", str(args.warmup),
                           "--repeats", str(args.repeats), "--seed", str(args.seed), "--input", "random", "--output-dir", str(directory)]
                print(f"[{state['completed_configurations'] + 1}/{len(configurations) * args.sweeps}] {name}", flush=True)
                started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
                started = time.monotonic()
                result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=args.timeout)
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "runner.stdout.txt").write_text(result.stdout, encoding="utf-8")
                (directory / "runner.stderr.txt").write_text(result.stderr, encoding="utf-8")
                record = {"configuration": name, "command": command, "exit_code": result.returncode,
                          "started_utc": started_utc, "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                          "elapsed_seconds": time.monotonic() - started}
                commands.append(record); write_json(output / "commands.json", commands)
                if result.returncode:
                    raise ValueError(f"Standalone benchmark rejected {name}: {result.stderr.strip()}")
                trials, workers, metadata = validate_artifacts(directory, args.repeats)
                for row in trials:
                    if row["variant"] != variant or row["mode"] != mode or int(row["n"]) != n or int(row["threads_requested"]) != threads:
                        raise ValueError("Per-configuration identity differs from requested experiment")
                    row.update(configuration=name, sweep=sweep)
                    identity_key = (n, args.seed)
                    if identity_key in input_identity and input_identity[identity_key] != row["input_hash"]:
                        raise ValueError("Input identity differs across matched variants")
                    input_identity[identity_key] = row["input_hash"]
                for worker in workers:
                    worker.update(configuration=name, sweep=sweep)
                # Independent NumPy checks happen after the timed child exits, before the next configuration.
                check = independent_check(directory, n, references)
                check.update(configuration=name, input_hash=trials[0]["input_hash"])
                independent.append(check)
                all_trials.extend(trials); all_workers.extend(workers)
                compact = evidence / "runs" / name; compact.mkdir(parents=True)
                for filename in ("metadata.json", "validation.json", "timings.csv", "per_thread.csv", "runner.stdout.txt", "runner.stderr.txt"):
                    shutil.copyfile(directory / filename, compact / filename)
                write_json(compact / "independent_validation.json", check)
                state["completed_configurations"] += 1
                for folder in (output, evidence):
                    write_json(folder / "campaign.json", state)
                    write_csv(folder / "benchmark.csv", all_trials)
                    write_csv(folder / "per_thread.csv", all_workers)
        if source_identity()["files"] != identity["files"] or sha256(binary) != state["binary_sha256"]:
            raise ValueError("Source or binary changed during the campaign")
        state.update(status="complete", finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                     measured_trial_count=len(all_trials), worker_record_count=len(all_workers), independent_checks=len(independent))
        for folder in (output, evidence):
            write_csv(folder / "summary.csv", summarise(all_trials, all_workers))
            write_json(folder / "independent_validation.json", independent)
            write_json(folder / "commands.json", commands)
            write_json(folder / "campaign.json", state)
        # Keep aggregate records directly reviewable and bundle the many small
        # per-configuration files. Large raw matrices remain intact in output.
        run_root = (evidence / "runs").resolve()
        if not run_root.is_relative_to(evidence) or run_root.is_symlink():
            raise ValueError("Unexpected compact per-run archive source")
        per_run_files = {path.relative_to(run_root).as_posix(): sha256(path)
                         for path in sorted(run_root.rglob("*")) if path.is_file()}
        archive_path = evidence / "configuration_records.zip"
        with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED) as archive:
            for name in per_run_files:
                archive.write(run_root / name, name)
        with zipfile.ZipFile(archive_path) as archive:
            for name, digest in per_run_files.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError("Per-configuration archive did not retain identical bytes")
        write_json(evidence / "configuration_records.json", {"archive": archive_path.name, "sha256": sha256(archive_path),
                   "files": per_run_files, "raw_matrix_policy": "Large A/B/C matrices remain in the ignored raw campaign; their input/output SHA256 values are recorded in independent_validation.json."})
        # This directory was created above in a fresh, previously absent evidence
        # root. Verify containment immediately before removing only its copies.
        if run_root != (evidence / "runs").resolve() or not run_root.is_relative_to(evidence):
            raise ValueError("Unexpected per-run copy cleanup target")
        shutil.rmtree(run_root)
        manifest = {path.relative_to(evidence).as_posix(): sha256(path) for path in sorted(evidence.rglob("*")) if path.is_file()}
        write_json(evidence / "SHA256.json", manifest)
        print(f"Complete: {len(all_trials)} trials across {state['completed_configurations']} configurations; evidence: {evidence}", flush=True)
        return evidence
    except BaseException as error:
        state.update(status="failed", error=str(error), finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        for folder in (output, evidence):
            write_json(folder / "campaign.json", state)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--output-dir", required=True, help="New large raw campaign path, normally ignored build/results")
    parser.add_argument("--evidence-dir", required=True, help="New compact evidence directory")
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--blocks", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweeps", type=int, choices=[1, 2], default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--cpu-list", type=int, nargs="+", help="Explicit inherited process CPU affinity; defaults to the existing OS allowance")
    args = parser.parse_args()
    try:
        execute(args)
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"CPU locality campaign failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
