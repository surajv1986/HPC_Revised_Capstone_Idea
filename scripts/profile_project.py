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
import sys

from kaggle_run import (ROOT, discover_tool, new_directory, process_cpu_allowance,
                        run_logged, utc_now, write_json)

ALL_TOOLS = ("nsys", "ncu", "sanitizer", "perf")
# Device-memory and L2 traffic for the arithmetic-intensity/roofline analysis (scripts/roofline.py).
NCU_TRAFFIC_METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum", "gpu__time_duration.sum")
# Cache events for the CPU variants; perf reports unsupported events as <not supported> without failing.
PERF_EVENTS = ("cycles", "instructions", "cache-references", "cache-misses",
               "L1-dcache-loads", "L1-dcache-load-misses", "LLC-loads", "LLC-load-misses", "task-clock")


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


def verify_capture(output: Path, scope: str) -> None:
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    validation = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    profile = metadata.get("profiling", {})
    if (metadata.get("mode") != "profile" or profile.get("scope") != scope or
            profile.get("captured_launches") != 1 or profile.get("benchmark_rows_written") is not False or
            validation.get("passed") is not True):
        raise ValueError(f"Missing successful, isolated {scope} capture metadata in {output}")
    with (output / "timings.csv").open(newline="", encoding="utf-8") as stream:
        if list(csv.DictReader(stream)):
            raise ValueError("A profiler-only execution unexpectedly wrote benchmark timing rows")


def resolve_report_artifact(prefix: Path, tool: str) -> Path:
    suffixes = (".ncu-rep", ".nsight-cuprof") if tool == "ncu" else (".nsys-rep", ".qdrep")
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
            verify_capture(app_output, scope)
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


def exported_gpu_evidence(tool: str, variant: str, text: str) -> dict:
    """Require exported device observations, rather than a report file alone."""
    marker = "basic_matmul" if variant == "cuda-basic" else "tiled_matmul"
    if tool == "nsys":
        kernels = []
        for row in csv_rows(text, {"Name", "Instances", "Total Time (ns)"}):
            try:
                if marker in row["Name"] and positive_number(row["Total Time (ns)"]):
                    kernels.append(positive_number(row["Instances"]))
            except ValueError:
                continue
        if sum(kernels) != 1:
            raise ValueError("Export must contain exactly one selected CUDA kernel event")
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
        if h2d != 2 or d2h != 1:
            raise ValueError("Operation export needs two H2D copies and one D2H copy")
        return {"selected_kernel_events": 1, "h2d_copy_events": 2, "d2h_copy_events": 1}
    metrics = 0
    for row in csv_rows(text, {"Kernel Name", "Metric Name", "Metric Value"}):
        try:
            number = float(row["Metric Value"].replace(",", ""))
            if marker in row["Kernel Name"] and row["Metric Name"] and math.isfinite(number):
                metrics += 1
        except ValueError:
            continue
    if not metrics:
        raise ValueError("Export has no numeric device metrics for the selected kernel")
    return {"selected_kernel_metric_rows": metrics}


def accept_export(record: dict, directory: Path) -> None:
    record["collection_status"] = record["status"]
    try:
        exported = record["report_export"]
        if exported["status"] != "completed":
            raise ValueError("Profiler report export/import did not complete")
        text = (directory / exported["stdout"]).read_text(encoding="utf-8")
        record["exported_device_evidence"] = exported_gpu_evidence(record["tool"], record["variant"], text)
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
    output = new_directory(args.output_dir, "profiles")
    tools = {name: discover_tool("compute-sanitizer" if name == "sanitizer" else name) for name in requested}
    records = []
    summary = {"schema_version": 1, "status": "running", "started_utc": utc_now(),
               "binary": str(binary), "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
               "n": args.n, "seed": args.seed, "tools_requested": requested, "tools": tools,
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
            for variant in ("cuda-basic", "cuda-tiled"):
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
                               "--metrics", ",".join(NCU_TRAFFIC_METRICS), "--export", str(prefix)]
                    artifact = prefix.with_suffix(".ncu-rep")
                command += application(binary, app_output, variant, args.n, args.seed, scope)
                print(f"Collecting {name}: {variant}, scope={scope}", flush=True)
                record = run_logged(command, target, "profile", timeout=args.timeout)
                record.update(tool=name, variant=variant)
                artifact = resolve_report_artifact(prefix, name)
                record = analyse_profile(record, target, artifact, app_output, scope)
                if record["status"] == "completed":
                    if name == "nsys":
                        stats = [tool, "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum",
                                 "--format", "csv", str(artifact)]
                    else:
                        # The details page is long-form (Kernel Name, Metric Name, Metric Unit, Metric Value);
                        # base units keep byte counts in bytes for scripts/roofline.py.
                        stats = [tool, "--import", str(artifact), "--page", "details", "--csv",
                                 "--print-units", "base"]
                    record["report_export"] = run_logged(stats, target, "report-values", timeout=args.timeout)
                    accept_export(record, target)
                save(record)
        elif name == "sanitizer":
            for check in ("memcheck", "racecheck", "synccheck"):
                variants = ("cuda-basic", "cuda-tiled") if check == "memcheck" else ("cuda-tiled",)
                for variant in variants:
                    for n in (17, 33, 257):
                        target = directory / f"{check}-{variant}-n{n}"
                        target.mkdir()
                        command = [tool, "--tool", check, "--error-exitcode", "99"]
                        command += application(binary, target / "application", variant, n, args.seed)
                        print(f"Checking {check}: {variant}, N={n}", flush=True)
                        record = run_logged(command, target, "sanitizer", timeout=args.timeout)
                        record.update(tool=name, check=check, variant=variant, n=n,
                                      application_output=str(target / "application"),
                                      timing_policy="All timings from this instrumented execution are excluded from benchmark comparisons")
                        if record["status"] == "unsupported_environment":
                            record["reason"] = "Compute Sanitizer could not initialize instrumentation in this host/debugger environment. Numerical output may validate, but memory/race/synchronization checks have not passed. No debugger or driver state was changed."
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
                    command = [tool, "stat", "-x,", "-e", ",".join(PERF_EVENTS), "--", *app]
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
    required_sanitizer = 12 if "sanitizer" in requested and not args.cpu_only else 0
    sanitizer_complete = required_sanitizer > 0 and len(sanitizer_records) == required_sanitizer and all(r.get("status") == "completed" for r in sanitizer_records)
    incomplete = any(r["status"] != "completed" for r in records)
    fatal = failed_validation or any(sanitizer_failure_is_fatal(record) for record in records)
    summary.update({"status": "failed" if fatal else "partial" if incomplete else "complete", "finished_utc": utc_now(),
                    "gpu_profiler_evidence_available": sorted(successful_gpu),
                    "gpu_sanitizer_checks_complete": sanitizer_complete,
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
