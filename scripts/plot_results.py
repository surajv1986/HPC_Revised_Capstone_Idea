#!/usr/bin/env python3
"""Summarise validated raw trials and plot matched timing scopes with IQR bars."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import math
import os
from pathlib import Path
import sys

import numpy as np

from common import read_trials, write_json

SUMMARY_FIELDS = (
    "variant", "n", "threads_requested", "threads_actual", "tile", "seed", "input_hash",
    "atol", "rtol", "timing_scope", "trial_count", "median_ms", "q1_ms", "q3_ms", "iqr_ms",
    "gflops", "speedup", "speedup_baseline", "parallel_efficiency",
    "max_abs_error", "relative_frobenius_error",
    "active_device_count", "device_set_id",
)


def comparison_key(record: dict) -> tuple:
    return tuple(record[field] for field in ("n", "seed", "input_hash", "atol", "rtol"))


def summarise(rows: list[dict[str, str]]) -> list[dict]:
    groups = defaultdict(list)
    config_fields = ("variant", "n", "threads_requested", "threads_actual", "tile", "seed", "input_hash", "atol", "rtol",
                     "active_device_count", "device_set_id")
    observed_threads = defaultdict(set)
    observed_devices = defaultdict(set)
    for row in rows:
        key = tuple(row.get(field, "") for field in config_fields)
        requested_key = tuple(row.get(field, "") for field in config_fields if field != "threads_actual")
        observed_threads[requested_key].add(row["threads_actual"])
        device_key = tuple(row.get(field, "") for field in config_fields if field not in
                           ("threads_actual", "active_device_count", "device_set_id"))
        observed_devices[device_key].add((row.get("active_device_count", ""), row.get("device_set_id", "")))
        groups[key].append(row)
    if any(len(values) > 1 for values in observed_threads.values()):
        raise ValueError("Observed thread count changes within a configuration")
    if any(len(values) > 1 for values in observed_devices.values()):
        raise ValueError("Active device allocation changes within a configuration")
    summary = []
    for key, trials in groups.items():
        trial_ids = [int(row["trial"]) for row in trials]
        if sorted(trial_ids) != list(range(1, len(trials) + 1)):
            raise ValueError("Each configuration needs one contiguous, unique trial sequence starting at 1")
        config = dict(zip(config_fields, key))
        multi = config["variant"] == "cuda-multi"
        scopes = [("cpu_compute", "cpu_ms")] if config["variant"] in ("serial", "omp") else [
            ("gpu_max_device_interval" if multi else "gpu_kernel", "kernel_ms"),
            ("gpu_transfer_inclusive", "operation_ms")]
        for scope, field in (("gpu_resident_makespan", "resident_makespan_ms"),
                             ("gpu_device0_interval", "device0_kernel_ms"),
                             ("gpu_device1_interval", "device1_kernel_ms")):
            present = [row.get(field, "") not in (None, "") for row in trials]
            if any(present) and not all(present):
                raise ValueError(f"{field} changes availability within a configuration")
            if all(present):
                scopes.append((scope, field))
        for scope, field in scopes:
            values = np.asarray([float(row[field]) for row in trials], dtype=np.float64)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{field} must contain finite positive timings")
            q1, median, q3 = (float(value) for value in np.quantile(values, [0.25, 0.5, 0.75]))
            n = int(config["n"])
            record = {**config, "timing_scope": scope, "trial_count": len(values), "median_ms": median,
                      "q1_ms": q1, "q3_ms": q3, "iqr_ms": q3 - q1,
                      "gflops": "" if scope in ("gpu_max_device_interval", "gpu_device0_interval", "gpu_device1_interval")
                      else 2 * n ** 3 / (median * 1e6), "speedup": "",
                      "speedup_baseline": "", "parallel_efficiency": "",
                      "max_abs_error": max(float(row["max_abs_error"]) for row in trials),
                      "relative_frobenius_error": max(float(row["relative_frobenius_error"]) for row in trials)}
            summary.append(record)
    serial = {}
    basic = {}
    tiled = {}
    for record in summary:
        if record["variant"] == "serial":
            key = comparison_key(record)
            if key in serial:
                raise ValueError("Ambiguous serial baseline for matched input")
            serial[key] = record["median_ms"]
        elif record["variant"] == "cuda-basic" and record["timing_scope"] == "gpu_kernel":
            key = (*comparison_key(record), record["tile"], record["device_set_id"])
            if key in basic:
                raise ValueError("Ambiguous basic CUDA baseline")
            basic[key] = record["median_ms"]
        elif record["variant"] == "cuda-tiled" and record["timing_scope"] == "gpu_resident_makespan":
            key = (*comparison_key(record), record["tile"], record["device_set_id"])
            if key in tiled:
                raise ValueError("Ambiguous tiled resident makespan baseline")
            tiled[key] = record["median_ms"]
    for record in summary:
        baseline_key = comparison_key(record)
        variant, scope = record["variant"], record["timing_scope"]
        if variant in ("serial", "omp") and baseline_key in serial:
            record["speedup"] = serial[baseline_key] / record["median_ms"]
            record["speedup_baseline"] = "serial_cpu_compute"
            if variant == "omp":
                record["parallel_efficiency"] = record["speedup"] / int(record["threads_actual"])
        elif scope == "gpu_transfer_inclusive" and baseline_key in serial:
            record["speedup"] = serial[baseline_key] / record["median_ms"]
            record["speedup_baseline"] = "serial_cpu_compute / gpu_transfer_inclusive"
        elif variant == "cuda-tiled" and scope == "gpu_kernel":
            basic_key = (*baseline_key, record["tile"], record["device_set_id"])
            if basic_key in basic:
                record["speedup"] = basic[basic_key] / record["median_ms"]
                record["speedup_baseline"] = "cuda-basic_gpu_kernel"
        elif variant == "cuda-multi" and scope == "gpu_resident_makespan":
            # Match one active GPU in this same campaign and multi-device set.
            # A max event interval never enters collaborative throughput/scaling.
            active = int(record["active_device_count"] or 0)
            device_ids = set(record["device_set_id"].split("+")) - {""}
            candidates = [value for key, value in tiled.items() if key[:-1] == (*baseline_key, record["tile"])
                          and key[-1] and key[-1] in device_ids]
            if len(candidates) == 1 and active == len(device_ids) and active > 0:
                record["speedup"] = candidates[0] / record["median_ms"]
                record["speedup_baseline"] = "cuda-tiled_1gpu_resident_makespan"
                record["parallel_efficiency"] = record["speedup"] / active
    return sorted(summary, key=lambda row: (int(row["n"]), row["variant"],
                                           int(row["threads_actual"] or 0), row["timing_scope"]))


def write_summary(path: Path, summary: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def label(record: dict) -> str:
    return f"OpenMP p={record['threads_actual']}" if record["variant"] == "omp" else record["variant"]


def series_key(record: dict) -> tuple:
    return (label(record), record["seed"], record["atol"], record["rtol"], record["timing_scope"],
            record.get("active_device_count", ""), record.get("device_set_id", ""))


def make_plots(summary: list[dict], output: Path) -> list[str]:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Matplotlib is required for plots. Install requirements.txt, then rerun this command.") from exc
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 10})
    files = []

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename)
        plt.close(fig)
        files.append(filename)

    runtime = [r for r in summary if r["timing_scope"] in ("cpu_compute", "gpu_transfer_inclusive")]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    grouped = defaultdict(list)
    for record in runtime:
        grouped[series_key(record)].append(record)
    for key, values in grouped.items():
        values.sort(key=lambda r: int(r["n"]))
        y = np.array([r["median_ms"] for r in values])
        errors = np.array([[r["median_ms"] - r["q1_ms"] for r in values],
                           [r["q3_ms"] - r["median_ms"] for r in values]])
        scope = "compute" if key[4] == "cpu_compute" else "H2D + kernel + D2H"
        ax.errorbar([int(r["n"]) for r in values], y, yerr=errors, marker="o", capsize=3,
                    label=f"{key[0]} ({scope}, seed {key[1]})")
    title = "CPU compute and GPU transfer-inclusive operation" if any(
        r["timing_scope"] == "gpu_transfer_inclusive" for r in runtime) else "CPU compute runtime"
    ax.set(xlabel="Square matrix dimension N", ylabel="Median runtime (ms), bars show IQR", title=title)
    ax.set_xscale("log", base=2)
    dimensions = sorted({int(r["n"]) for r in runtime})
    ax.set_xticks(dimensions, [str(n) for n in dimensions])
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    save(fig, "runtime_by_size.png")

    cpu = [r for r in summary if r["variant"] == "omp" and r["speedup"] != ""]
    if cpu:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        grouped = defaultdict(list)
        for record in cpu:
            grouped[comparison_key(record)].append(record)
        for key, values in grouped.items():
            values.sort(key=lambda r: int(r["threads_actual"]))
            x = [int(r["threads_actual"]) for r in values]
            name = f"N={key[0]}, seed={key[1]}"
            axes[0].plot(x, [r["speedup"] for r in values], marker="o", label=name)
            axes[1].plot(x, [r["parallel_efficiency"] for r in values], marker="o", label=name)
        for ax in axes:
            ax.set_xlabel("Observed OpenMP threads")
            ax.axhline(1, color="grey", linestyle="--", linewidth=0.8)
        axes[0].set(ylabel="Serial / OpenMP median compute time", title="CPU speedup")
        axes[1].set(ylabel="Speedup / observed threads", title="Parallel efficiency")
        axes[0].legend(fontsize=8)
        save(fig, "cpu_scaling.png")

    gpu = [r for r in summary if r["variant"].startswith("cuda")]
    if gpu:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        grouped = defaultdict(list)
        for record in gpu:
            grouped[series_key(record)].append(record)
        for key, values in grouped.items():
            values.sort(key=lambda r: int(r["n"]))
            errors = np.array([[r["median_ms"] - r["q1_ms"] for r in values],
                               [r["q3_ms"] - r["median_ms"] for r in values]])
            scope = {"gpu_kernel": "resident event interval", "gpu_max_device_interval": "max device interval (not makespan)",
                     "gpu_resident_makespan": "resident host makespan", "gpu_device0_interval": "device 0 event interval",
                     "gpu_device1_interval": "device 1 event interval",
                     "gpu_transfer_inclusive": "H2D + kernel + D2H"}[key[4]]
            ax.errorbar([int(r["n"]) for r in values], [r["median_ms"] for r in values],
                        yerr=errors, marker="o", capsize=3, label=f"{key[0]} {scope}")
        ax.set(xlabel="Square matrix dimension N", ylabel="Median time (ms), bars show IQR",
               title="GPU resident kernel and transfer-inclusive timings")
        ax.set_xscale("log", base=2)
        dimensions = sorted({int(r["n"]) for r in gpu})
        ax.set_xticks(dimensions, [str(n) for n in dimensions])
        ax.set_yscale("log")
        ax.legend(fontsize=8)
        save(fig, "gpu_timing_breakdown.png")

    tiled = [r for r in summary if r["variant"] == "cuda-tiled" and
             r["timing_scope"] == "gpu_kernel" and r["speedup"] != ""]
    if tiled:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        grouped = defaultdict(list)
        for record in tiled:
            grouped[(record["seed"], record["tile"], record["atol"], record["rtol"])].append(record)
        for key, values in grouped.items():
            values.sort(key=lambda r: int(r["n"]))
            ax.plot([int(r["n"]) for r in values], [r["speedup"] for r in values], marker="o",
                    label=f"Tile={key[1]}, seed={key[0]}")
        ax.axhline(1, color="grey", linestyle="--")
        ax.set(xlabel="Square matrix dimension N", ylabel="Basic / tiled median kernel time",
               title="CUDA shared-memory tiling speedup")
        ax.legend(fontsize=8)
        save(fig, "gpu_tiling_speedup.png")

    multi_scaling = [r for r in summary if r["variant"] == "cuda-multi" and
                     r["timing_scope"] == "gpu_resident_makespan" and r["speedup"] != ""]
    if multi_scaling:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        grouped = defaultdict(list)
        for record in multi_scaling:
            grouped[series_key(record)].append(record)
        for key, values in grouped.items():
            values.sort(key=lambda r: int(r["n"]))
            ax.plot([int(r["n"]) for r in values], [r["speedup"] for r in values], marker="o",
                    label=f"{key[5]} active devices, seed {key[1]}")
        ax.axhline(1, color="grey", linestyle="--")
        ax.set(xlabel="Square matrix dimension N", ylabel="Single tiled / multi resident host makespan",
               title="Matched same-campaign multi-device scaling")
        ax.legend(fontsize=8)
        save(fig, "gpu_multi_scaling.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    grouped = defaultdict(list)
    error_configs = set()
    for record in summary:
        if record["timing_scope"] in ("cpu_compute", "gpu_kernel", "gpu_resident_makespan"):
            key = tuple(record.get(field, "") for field in ("variant", "n", "threads_actual", "device_set_id", "seed", "input_hash", "atol", "rtol"))
            if key in error_configs:
                continue
            error_configs.add(key)
            grouped[series_key(record)].append(record)
    for key, values in grouped.items():
        values.sort(key=lambda r: int(r["n"]))
        x = [int(r["n"]) for r in values]
        axes[0].plot(x, [r["max_abs_error"] for r in values], marker="o", label=key[0])
        axes[1].plot(x, [r["relative_frobenius_error"] for r in values], marker="o", label=key[0])
    axes[0].set(xlabel="Square matrix dimension N", ylabel="Maximum absolute error",
                title="Error against NumPy FP64 reference")
    axes[1].set(xlabel="Square matrix dimension N", ylabel="Relative Frobenius error",
                title="Whole-matrix relative error")
    axes[0].legend(fontsize=8)
    save(fig, "numerical_error.png")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="One benchmark.csv, containing one run only")
    parser.add_argument("--output-dir", help="Defaults to a plots directory beside the input CSV")
    args = parser.parse_args()
    try:
        source = Path(args.input).resolve()
        metadata_path = source.parent / "metadata.json"
        if metadata_path.is_file():
            import json
            run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if run_metadata.get("status") != "complete":
                raise ValueError("Refusing final plots for an incomplete or failed benchmark run")
        rows = read_trials(source)
        summary = summarise(rows)
        output = Path(args.output_dir).resolve() if args.output_dir else source.parent / "plots"
        output.mkdir(parents=True, exist_ok=True)
        write_summary(output / "summary.csv", summary)
        files = make_plots(summary, output)
        write_json(output / "plot_manifest.json", {
            "schema_version": 2,
            "input": str(source), "statistics": "median, Q1 and Q3 using NumPy linear quantiles",
            "speedup": "ratio of matched configuration medians; input hash, seed, N, tolerances must agree",
            "gflops": "2*N^3 / (median_ms*1e6); timing_scope identifies included work",
            "source_configuration_count": len({(r["variant"], r["n"], r["threads_requested"]) for r in rows}),
            "measured_trial_count": len(rows), "summary_scope_row_count": len(summary),
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "file_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ("summary.csv", *files)},
            "timing_note": "Device event intervals are not host makespans; max/per-device intervals have no aggregate GFLOPS or scaling ratio.",
            "files": ["summary.csv", *files]})
        print(f"Wrote summary.csv and {len(files)} plots to {output}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Plotting failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
