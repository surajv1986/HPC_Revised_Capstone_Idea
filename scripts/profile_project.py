#!/usr/bin/env python3
"""Collect actual profiler/sanitizer evidence, with explicit unavailable/denied states.

Instrumented executions remain separate from final benchmark CSVs. Missing optional
tools never become successful profiling evidence, and sanitizer findings fail this
command. No sudo, clock changes, performance-counter permission changes or package
installation is attempted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

from kaggle_run import (ROOT, discover_tool, new_directory, process_cpu_allowance,
                        run_logged, utc_now, write_json)

ALL_TOOLS = ("nsys", "ncu", "sanitizer", "perf")
GPU_VARIANTS = ("cuda-basic", "cuda-tiled", "cuda-multi")


def selected_variants(value: str | None = None, multi_gpu: bool = False,
                      cpu_only: bool = False) -> list[str]:
    if cpu_only and (multi_gpu or value):
        raise ValueError("--cpu-only conflicts with --multi-gpu and --variants")
    if value and multi_gpu:
        raise ValueError("Choose --multi-gpu or --variants, not both")
    if cpu_only:
        return []
    variants = value.split(",") if value is not None else list(GPU_VARIANTS if multi_gpu else GPU_VARIANTS[:2])
    if not variants or any(v not in GPU_VARIANTS for v in variants) or len(set(variants)) != len(variants):
        raise ValueError("--variants must select unique cuda-basic,cuda-tiled,cuda-multi names")
    return variants


def kernel_marker(variant: str) -> str:
    return {"cuda-basic": "basic_matmul", "cuda-tiled": "tiled_matmul", "cuda-multi": "tiled_matmul_rect"}[variant]


def matches_kernel(name: str, variant: str) -> bool:
    return kernel_marker(variant) in name and (variant != "cuda-tiled" or "tiled_matmul_rect" not in name)


def selected_tools(value: str) -> list[str]:
    if value in ("auto", "all"):
        return list(ALL_TOOLS)
    result = value.split(",")
    if not result or any(name not in ALL_TOOLS for name in result) or len(result) != len(set(result)):
        raise ValueError("--tools must be auto, all, or a comma-separated subset of nsys,ncu,sanitizer,perf")
    return result


def application(binary: Path, output: Path, variant: str, n: int, seed: int,
                scope: str | None = None, reference: Path | None = None) -> list[str]:
    args = [str(binary), "--variant", variant, "--n", str(n), "--threads", "1", "--tile", "16",
            "--seed", str(seed), "--input", "random", "--warmup", "1" if scope else "0",
            "--repeats", "1", "--atol", "0.001", "--rtol", "0.001", "--output-dir", str(output)]
    if scope:
        args += ["--profile-only", "--profile-scope", scope]
    if reference:
        args += ["--reference", str(reference)]
    return args


def verify_capture(output: Path, scope: str, variant: str | None = None) -> dict:
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    validation = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    profile = metadata.get("profiling", {})
    count = 2 if variant == "cuda-multi" else 1
    if (metadata.get("mode") != "profile" or profile.get("scope") != scope or
            profile.get("captured_launches") != count or profile.get("benchmark_rows_written") is not False or
            validation.get("passed") is not True):
        raise ValueError(f"Missing successful, isolated {scope} capture metadata in {output}")
    with (output / "timings.csv").open(newline="", encoding="utf-8") as stream:
        if list(csv.DictReader(stream)):
            raise ValueError("A profiler-only execution unexpectedly wrote benchmark timing rows")
    if variant:
        if metadata.get("variant") != variant or not metadata.get("input_hash"):
            raise ValueError("Capture metadata does not identify the requested variant/input")
        if scope == "operation" and profile.get("captured_operations") != 1:
            raise ValueError("Operation capture must contain one collaborative operation")
        if variant == "cuda-multi":
            if (metadata.get("devices_active") != 2 or metadata.get("active_device_ordinals") != [0, 1] or
                    profile.get("per_device_launches") != {"0": 1, "1": 1}):
                raise ValueError("Dual-device capture needs one verified launch on each of devices 0 and 1")
    return metadata


def resolve_report_artifact(prefix: Path, tool: str) -> Path:
    suffixes = (".ncu-rep", ".ncu-repz", ".nsight-cuprof") if tool == "ncu" else (".nsys-rep", ".qdrep")
    for suffix in suffixes:
        candidate = prefix.with_suffix(suffix)
        if candidate.is_file() and candidate.stat().st_size:
            return candidate
    # Some versions append an extra report suffix or a run index to the prefix.
    # Accept only known profiler report extensions, never a text log or empty stub.
    for candidate in sorted(prefix.parent.glob(prefix.name + "*")):
        if candidate.suffix in suffixes and candidate.is_file() and candidate.stat().st_size:
            return candidate
    return prefix.with_suffix(suffixes[0])


def sanitizer_failure_is_fatal(record: dict) -> bool:
    if record.get("tool") != "sanitizer":
        return False
    if record.get("status") == "unsupported_environment":
        return False
    return record.get("status") in ("failed", "timed_out") or record.get("exit_code") == 99


def analyse_profile(record: dict, directory: Path, artifact: Path, app_output: Path, scope: str) -> dict:
    record["capture_scope"] = scope
    record["artifact"] = str(artifact)
    record["application_output"] = str(app_output)
    if record["status"] == "completed":
        try:
            metadata = verify_capture(app_output, scope, record["variant"])
            if (metadata.get("n") != record["requested_n"] or metadata.get("seed") != record["requested_seed"] or
                    metadata.get("tile") != 16 or not metadata.get("device_id")):
                raise ValueError("Capture workload/device metadata does not match the requested profile")
            record["application_metadata"] = metadata
            record["n"] = metadata["n"]
            record["kernel_marker"] = kernel_marker(record["variant"])
            record["launch_count"] = metadata["profiling"]["captured_launches"]
            record["expected_devices"] = metadata.get("active_device_ordinals", [0])
            record["identity"] = {key: metadata.get(key) for key in ("variant", "n", "tile", "seed", "input_hash", "device_id")}
            record["identity"].update(source_tree_sha256=record["source_tree_sha256"], binary_sha256=record["binary_sha256"])
            record["validation_passed"] = True
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise ValueError(f"Profiler returned success without a nonempty report: {artifact}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            record["status"] = "failed"
            record["evidence_error"] = str(exc)
    return record


def csv_rows(text: str, required: set[str]) -> list[dict[str, str]]:
    """Read named tables from CLI exports that also contain diagnostic text."""
    header = None
    result = []
    for values in csv.reader(text.splitlines()):
        values = [value.strip() for value in values]
        if required.issubset(values):
            header = values
        elif header and len(values) == len(header):
            result.append(dict(zip(header, values)))
        else:
            header = None
    return result


def positive_number(value: str) -> float:
    number = float(value.replace(",", ""))
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Expected a finite positive profiler value")
    return number


def device_ordinal(row: dict) -> int | None:
    for key, value in row.items():
        if re.sub(r"[^a-z]", "", key.lower()) in ("device", "deviceid", "gpuid"):
            match = re.fullmatch(r"\s*(\d+)\s*", value) or re.search(r"\((\d+)\)\s*$", value)
            if match:
                return int(match.group(1))
    return None


def exported_gpu_evidence(tool: str, variant: str, text: str,
                          expected_devices: list[int] | None = None) -> dict:
    """Require exported device observations, rather than a report file alone."""
    expected_count = 2 if variant == "cuda-multi" else 1
    if tool == "nsys":
        kernels = []
        for row in csv_rows(text, {"Name", "Instances", "Total Time (ns)"}):
            try:
                if matches_kernel(row["Name"], variant) and positive_number(row["Total Time (ns)"]):
                    kernels.append(positive_number(row["Instances"]))
            except ValueError:
                continue
        if sum(kernels) != expected_count:
            raise ValueError(f"Export must contain exactly {expected_count} selected CUDA kernel events")
        h2d = d2h = 0.0
        for row in csv_rows(text, {"Operation", "Count"}):
            try:
                count = positive_number(row["Count"])
            except ValueError:
                continue
            name = row["Operation"].lower().replace("-", "").replace(" ", "")
            # Time and size reports repeat the same copy counts. Use the maximum,
            # rather than counting the same events again in each exported table.
            if "hosttodevice" in name or "htod" in name:
                h2d = max(h2d, count)
            elif "devicetohost" in name or "dtoh" in name:
                d2h = max(d2h, count)
        if h2d != 2 * expected_count or d2h != expected_count:
            raise ValueError("Operation export needs two H2D copies and one D2H copy per active device")
        evidence = {"selected_kernel_events": expected_count, "h2d_copy_events": int(h2d), "d2h_copy_events": int(d2h)}
        if variant == "cuda-multi":
            by_device = {}
            for row in csv_rows(text, {"Name"}):
                ordinal = device_ordinal(row)
                if ordinal is None:
                    continue
                events = by_device.setdefault(ordinal, {"kernels": 0, "h2d": 0, "d2h": 0})
                name = row["Name"].lower().replace("-", "").replace(" ", "")
                if matches_kernel(row["Name"], variant):
                    events["kernels"] += 1
                elif "hosttodevice" in name or "htod" in name:
                    events["h2d"] += 1
                elif "devicetohost" in name or "dtoh" in name:
                    events["d2h"] += 1
            expected = expected_devices if expected_devices is not None else [0, 1]
            if (set(by_device) != set(expected) or
                    any(by_device[d] != {"kernels": 1, "h2d": 2, "d2h": 1} for d in expected)):
                raise ValueError("Dual-device export lacks per-device kernel/copy observations; aggregate counts cannot prove two devices")
            evidence["per_device_events"] = {str(d): by_device[d] for d in expected}
        return evidence
    metrics = 0
    launches = {}
    for row in csv_rows(text, {"Kernel Name", "Metric Name", "Metric Value"}):
        try:
            number = float(row["Metric Value"].replace(",", ""))
            if matches_kernel(row["Kernel Name"], variant) and row["Metric Name"] and math.isfinite(number):
                metrics += 1
                ordinal = device_ordinal(row)
                if ordinal is not None and row.get("ID"):
                    launches.setdefault(ordinal, set()).add(row["ID"])
        except ValueError:
            continue
    if not metrics:
        raise ValueError("Export has no numeric device metrics for the selected kernel")
    if expected_devices is not None or variant == "cuda-multi":
        expected = expected_devices if expected_devices is not None else [0, 1]
        if set(launches) != set(expected) or any(len(launches[d]) != 1 for d in expected):
            raise ValueError("Export must identify exactly one selected application launch per expected device")
    return {"selected_kernel_metric_rows": metrics,
            "per_device_launch_ids": {str(d): sorted(ids) for d, ids in launches.items()}}


def accept_export(record: dict, directory: Path) -> None:
    record["collection_status"] = record["status"]
    try:
        exported = record["report_export"]
        if exported["status"] != "completed":
            raise ValueError("Profiler report export/import did not complete")
        text = (directory / exported["stdout"]).read_text(encoding="utf-8")
        record["exported_device_evidence"] = exported_gpu_evidence(record["tool"], record["variant"], text,
                                                                  record.get("expected_devices"))
    except (KeyError, OSError, ValueError) as exc:
        record["status"] = "capture_only"
        record["evidence_error"] = str(exc)


def execute(args: argparse.Namespace) -> tuple[Path, bool]:
    binary = Path(args.binary).resolve()
    if not binary.is_file():
        raise ValueError(f"Benchmark binary not found: {binary}")
    if args.n < 16 or not 0 <= args.seed <= 4294967295:
        raise ValueError("Profile N must be >=16 and seed must fit uint32")
    requested = selected_tools(args.tools)
    variants = selected_variants(getattr(args, "variants", None), getattr(args, "multi_gpu", False), args.cpu_only)
    from common import environment_metadata
    environment = environment_metadata(binary)
    output = new_directory(args.output_dir, "profiles")
    tools = {name: discover_tool("compute-sanitizer" if name == "sanitizer" else name) for name in requested}
    records = []
    summary = {"schema_version": 1, "status": "running", "started_utc": utc_now(),
               "binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
               "n": args.n, "seed": args.seed, "tools_requested": requested, "tools": tools,
               "variants_requested": variants, "environment": environment, "source_tree": environment["source_tree"],
               "cpu_only": args.cpu_only, "runs": records,
               "benchmark_policy": "Instrumented samples are excluded from final uninstrumented benchmark CSVs.",
               "transfer_policy": "Nsight Systems captures one H2D(A,B), kernel, D2H(C), completion operation. "
                                  "CUDA timeline copy events give direct transfer evidence. The difference between "
                                  "separately measured operation and resident-kernel time is only a residual estimate, "
                                  "which also includes launch/synchronization/host overhead; it is not a direct copy measurement.",
               "interpretation_required": "Inspect actual reports and explain the limiting resource. "
                                          "Tool execution alone does not establish a bottleneck."}
    write_json(output / "profile_summary.json", summary)

    def save(record: dict) -> None:
        records.append(record)
        write_json(output / "profile_summary.json", summary)

    ready = {}
    if any(name != "perf" for name in requested):
        for variant in variants:
            target = output / "preflight" / variant
            app_output = target / "application"
            record = run_logged(application(binary, app_output, variant, 17, args.seed), target,
                                "device-check", timeout=min(args.timeout, 120), live=True)
            record.update(tool="application_preflight", variant=variant, application_output=str(app_output))
            if record["status"] == "completed":
                try:
                    meta = json.loads((app_output / "metadata.json").read_text(encoding="utf-8"))
                    validation = json.loads((app_output / "validation.json").read_text(encoding="utf-8"))
                    if validation.get("passed") is not True:
                        raise ValueError("GPU preflight output did not pass numerical validation")
                    if variant == "cuda-multi" and (meta.get("devices_active") != 2 or meta.get("active_device_ordinals") != [0, 1]):
                        raise ValueError("Dual-device preflight did not execute on both requested devices")
                    record["validation_passed"] = True
                    record["devices"] = meta.get("devices", [])
                except (OSError, ValueError) as exc:
                    record.update(status="failed", evidence_error=str(exc))
            else:
                message = "\n".join((target / record[key]).read_text(encoding="utf-8") for key in ("stdout", "stderr")).lower()
                if any(marker in message for marker in ("requires at least 2 cuda", "no cuda-capable device", "no cuda support",
                                                         "cuda driver version is insufficient", "no cuda-capable device is detected")):
                    record.update(status="unsupported_environment", reason="Requested CUDA devices/build are unavailable; no GPU check passed")
            ready[variant] = record["status"] == "completed"
            save(record)

    for name in requested:
        if args.cpu_only and name != "perf":
            save({"tool": name, "status": "skipped", "reason": "Explicit --cpu-only mode"})
            continue
        tool = tools[name]
        if not tool:
            save({"tool": name, "status": "unavailable", "reason": "Executable not found; no profiling or sanitizer claim is possible"})
            continue
        directory = output / name
        directory.mkdir()
        version = run_logged([tool, "--version"], directory, "version", timeout=45)
        if name in ("nsys", "ncu"):
            for variant in variants:
                if not ready.get(variant):
                    save({"tool": name, "variant": variant, "status": "skipped", "reason": "Device/application preflight did not pass"})
                    continue
                target = directory / variant
                target.mkdir()
                app_output = target / "application"
                scope = "operation" if name == "nsys" else "kernel"
                prefix = target / "capture"
                if name == "nsys":
                    command = [tool, "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                               "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                               "--output", str(prefix)]
                    artifact = prefix.with_suffix(".nsys-rep")
                else:
                    command = [tool, "--profile-from-start", "off", "--clock-control", "none",
                               "--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis",
                               "--section", "Occupancy", "--section", "LaunchStats",
                               "--metrics", "dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum",
                               "--devices", "0,1" if variant == "cuda-multi" else "0", "--export", str(prefix)]
                    artifact = prefix.with_suffix(".ncu-rep")
                command += application(binary, app_output, variant, args.n, args.seed, scope)
                print(f"Collecting {name}: {variant}, scope={scope}", flush=True)
                record = run_logged(command, target, "profile", timeout=args.timeout, live=True)
                record.update(tool=name, variant=variant, requested_n=args.n, requested_seed=args.seed,
                              source_tree_sha256=environment["source_tree"]["sha256"],
                              binary_sha256=summary["binary_sha256"])
                artifact = resolve_report_artifact(prefix, name)
                record = analyse_profile(record, target, artifact, app_output, scope)
                if record["status"] == "completed":
                    if name == "nsys":
                        stats = [tool, "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum" +
                                 (",cuda_gpu_trace" if variant == "cuda-multi" else ""),
                                 "--format", "csv", str(artifact)]
                    else:
                        stats = [tool, "--import", str(artifact), "--page", "raw", "--csv"]
                    record["report_export"] = run_logged(stats, target, "report-values", timeout=args.timeout)
                    accept_export(record, target)
                save(record)
        elif name == "sanitizer":
            for check in ("memcheck", "racecheck", "synccheck"):
                checked_variants = variants if check == "memcheck" else [v for v in variants if v != "cuda-basic"]
                for variant in checked_variants:
                    if not ready.get(variant):
                        save({"tool": name, "check": check, "variant": variant, "status": "skipped", "reason": "Device/application preflight did not pass"})
                        continue
                    for n in (17, 33, 257):
                        target = directory / f"{check}-{variant}-n{n}"
                        target.mkdir()
                        command = [tool, "--tool", check, "--error-exitcode", "99"]
                        command += application(binary, target / "application", variant, n, args.seed)
                        print(f"Checking {check}: {variant}, N={n}", flush=True)
                        record = run_logged(command, target, "sanitizer", timeout=args.timeout, live=True)
                        record.update(tool=name, check=check, variant=variant, n=n,
                                      application_output=str(target / "application"),
                                      timing_policy="All timings from this instrumented execution are excluded from benchmark comparisons")
                        if record["status"] == "unsupported_environment":
                            record["reason"] = "Compute Sanitizer could not initialize instrumentation in this host/debugger environment. Numerical output may validate, but memory/race/synchronization checks have not passed. No debugger or driver state was changed."
                        elif record["status"] == "completed":
                            log = "\n".join((target / record[key]).read_text(encoding="utf-8") for key in ("stdout", "stderr"))
                            if not re.search(r"(?:ERROR SUMMARY:\s*0 errors|RACECHECK SUMMARY:\s*0 hazards)", log):
                                record.update(status="capture_only", evidence_error="No zero-error instrumentation summary; exit zero alone does not prove sanitizer coverage")
                            try:
                                meta = json.loads((target / "application" / "metadata.json").read_text(encoding="utf-8"))
                                if variant == "cuda-multi" and (meta.get("devices_active") != 2 or meta.get("active_device_ordinals") != [0, 1]):
                                    raise ValueError("Sanitizer application did not establish execution on two devices")
                                record["devices"] = meta.get("devices", [])
                            except (OSError, ValueError) as exc:
                                record.update(status="failed", evidence_error=str(exc))
                        save(record)
        elif name == "perf":
            # Probe only the current process permission. Never change perf_event_paranoid or use sudo.
            probe = run_logged([tool, "stat", "-e", "cycles", "--", sys.executable, "-c", "pass"], directory, "permission-probe", timeout=45)
            if probe["status"] != "completed":
                probe.update(tool=name, phase="permission_probe", reason="CPU perf collection is unavailable for this process; no permission changes attempted")
                save(probe)
                continue
            try:
                from common import prepare_reference
                reference = prepare_reference(binary, directory / "reference", args.n, args.seed, "random")
                for variant in ("serial", "omp"):
                    target = directory / variant
                    target.mkdir()
                    app = application(binary, target / "application", variant, args.n, args.seed,
                                      reference=reference["path"])
                    if variant == "omp":
                        app[app.index("--threads") + 1] = str(min(4, process_cpu_allowance()))
                    command = [tool, "stat", "-x,", "-e", "cycles,instructions,cache-references,cache-misses,task-clock", "--", *app]
                    record = run_logged(command, target, "perf-stat", timeout=args.timeout)
                    record.update(tool=name, variant=variant,
                                  scope="Whole process: startup, generation, FP32 compute and validation. FP64 reference is precomputed outside this process; counters are not claimed as compute-region-only.")
                    save(record)
            except (OSError, ValueError, RuntimeError) as exc:
                save({"tool": name, "status": "failed", "reason": str(exc)})
    failed_validation = False
    for record in records:
        if record.get("application_output"):
            validation_path = Path(record["application_output"]) / "validation.json"
            if validation_path.is_file():
                try:
                    passed = json.loads(validation_path.read_text(encoding="utf-8")).get("passed")
                    record["validation_passed"] = passed
                    failed_validation = failed_validation or passed is False
                except (OSError, ValueError):
                    record["validation_passed"] = None
        if record.get("tool") == "sanitizer" and record.get("status") == "completed" and record.get("validation_passed") is not True:
            record["status"] = "failed"
            record["evidence_error"] = "Sanitizer success lacks a passing application validation record"
    successful_gpu = {r.get("tool") for r in records if r.get("status") == "completed" and r.get("tool") in ("nsys", "ncu")}
    sanitizer_records = [r for r in records if r.get("tool") == "sanitizer"]
    required_sanitizer = sum(3 * (1 if v == "cuda-basic" else 3) for v in variants) if "sanitizer" in requested else 0
    sanitizer_complete = required_sanitizer > 0 and len(sanitizer_records) == required_sanitizer and all(r.get("status") == "completed" for r in sanitizer_records)
    incomplete = any(r["status"] != "completed" for r in records)
    fatal = failed_validation or any(sanitizer_failure_is_fatal(record) for record in records) or any(
        r.get("tool") == "application_preflight" and r["status"] in ("failed", "timed_out") for r in records)
    summary.update({"status": "failed" if fatal else "partial" if incomplete else "complete", "finished_utc": utc_now(),
                    "gpu_profiler_evidence_available": sorted(successful_gpu),
                    "gpu_sanitizer_checks_complete": sanitizer_complete,
                    "required_sanitizer_checks": required_sanitizer,
                    "bottleneck_requirement": "Actual profiler captures require interpretation" if successful_gpu else
                                               "Incomplete: no successful GPU profiler capture; use a host with profiler access or qualified CPU perf evidence",
                    "correctness_blocker": fatal})
    write_json(output / "profile_summary.json", summary)
    print(f"Profiling status: {summary['status']}. Inspect {output / 'profile_summary.json'}", flush=True)
    return output, fatal or (args.strict and incomplete)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--tools", default="auto")
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600, help="Per profiler/sanitizer command timeout in seconds")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--multi-gpu", action="store_true", help="Profile and sanitize cuda-multi in addition to both single-device variants")
    parser.add_argument("--variants", help="Explicit comma-separated CUDA variants; mutually exclusive with --multi-gpu/--cpu-only")
    parser.add_argument("--strict", action="store_true", help="Return nonzero for any unavailable, denied, skipped or failed requested tool")
    args = parser.parse_args()
    try:
        if args.timeout < 1:
            raise ValueError("Timeout must be positive")
        _, failure = execute(args)
        return 1 if failure else 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Profiling failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
