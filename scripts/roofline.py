#!/usr/bin/env python3
"""Arithmetic intensity and roofline view for the four matrix-multiplication variants.

Every variant performs the same 2*N^3 floating-point operations on FP32 (4-byte) data;
only the bytes moved differ. Three analytic traffic models are reported per configuration:

* compulsory  - A and B read once, C written once: 12*N^2 bytes, so AI = N/6 FLOP/byte.
                The best any implementation could do (perfect on-chip reuse).
* no_reuse    - every multiply-add fetches one A and one B element from memory, C written
                once: 8*N^3 + 4*N^2 bytes, so AI ~= 0.25. Models serial, omp and cuda-basic
                when caches give no help; real caches move these variants above this bound.
* tiled       - cuda-tiled with tile T: ceil(N/T)^2 blocks each load ceil(N/T) pairs of TxT
                tiles: 8*T^2*ceil(N/T)^3 + 4*N^2 bytes, so AI ~= T/4 (4 FLOP/byte at T=16).

When an Nsight Compute export from profile_project.py is supplied, the measured DRAM and L2
intensities 2*N^3 / bytes are added for the profiled N. Achieved GFLOPS come from the
benchmark summary (kernel scope for GPU variants, compute scope for CPU variants).
Peak compute and bandwidth are hardware properties: pass them explicitly for the device
actually used, otherwise the plot shows achieved points and analytic intensities only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

FP32_BYTES = 4
OUTPUT_FIELDS = (
    "variant", "n", "threads_actual", "tile", "timing_scope", "median_ms", "achieved_gflops",
    "ai_compulsory", "ai_model", "ai_model_name", "measured_dram_bytes", "ai_measured_dram",
    "measured_l2_bytes", "ai_measured_l2", "bound_at_model_ai_gflops",
)


def flops(n: int) -> float:
    return 2.0 * n ** 3


def compulsory_bytes(n: int) -> float:
    return 3.0 * FP32_BYTES * n * n


def no_reuse_bytes(n: int) -> float:
    return 2.0 * FP32_BYTES * n ** 3 + FP32_BYTES * n * n


def tiled_bytes(n: int, tile: int) -> float:
    if tile < 1:
        raise ValueError("Tile must be positive")
    steps = math.ceil(n / tile)
    return 2.0 * FP32_BYTES * tile * tile * steps ** 3 + FP32_BYTES * n * n


def model_for(variant: str, n: int, tile: int | None) -> tuple[str, float]:
    if variant == "cuda-tiled":
        return f"tiled_T{tile}", flops(n) / tiled_bytes(n, int(tile or 16))
    return "no_reuse", flops(n) / no_reuse_bytes(n)


def roof(ai: float, peak_gflops: float | None, peak_bandwidth_gbs: float | None) -> float | str:
    if not peak_gflops or not peak_bandwidth_gbs:
        return ""
    return min(peak_gflops, ai * peak_bandwidth_gbs)


def parse_ncu_details(text: str) -> dict[str, dict[str, float]]:
    """Return {kernel_marker: {metric: value}} from an `ncu --page details --csv` export."""
    wanted = {"dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum", "gpu__time_duration.sum"}
    result: dict[str, dict[str, float]] = {}
    header = None
    for values in csv.reader(text.splitlines()):
        values = [value.strip() for value in values]
        if {"Kernel Name", "Metric Name", "Metric Value"}.issubset(values):
            header = values
            continue
        if not header or len(values) != len(header):
            continue
        row = dict(zip(header, values))
        name = row["Metric Name"]
        if name not in wanted:
            continue
        kernel = "basic_matmul" if "basic_matmul" in row["Kernel Name"] else (
            "tiled_matmul" if "tiled_matmul" in row["Kernel Name"] else None)
        if kernel is None:
            continue
        try:
            number = float(row["Metric Value"].replace(",", ""))
        except ValueError:
            continue
        unit = row.get("Metric Unit", "").lower()
        scale = {"kbyte": 1e3, "mbyte": 1e6, "gbyte": 1e9, "kibyte": 1024.0, "mibyte": 1024.0 ** 2,
                 "gibyte": 1024.0 ** 3}.get(unit, 1.0)
        if math.isfinite(number):
            result.setdefault(kernel, {})[name] = number * scale
    return result


def load_measured(profile_dir: Path | None) -> tuple[int | None, dict[str, dict[str, float]]]:
    """Read Nsight Compute exports written by profile_project.py, if any were completed."""
    if profile_dir is None:
        return None, {}
    summary_path = profile_dir / "profile_summary.json"
    if not summary_path.is_file():
        raise ValueError(f"No profile_summary.json in {profile_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    measured: dict[str, dict[str, float]] = {}
    for record in summary.get("runs", []):
        export = record.get("report_export") or {}
        if record.get("tool") != "ncu" or export.get("status") != "completed":
            continue
        stdout = profile_dir / "ncu" / record["variant"] / export["stdout"]
        if stdout.is_file():
            parsed = parse_ncu_details(stdout.read_text(encoding="utf-8"))
            marker = "basic_matmul" if record["variant"] == "cuda-basic" else "tiled_matmul"
            if marker in parsed:
                measured[record["variant"]] = parsed[marker]
    return int(summary["n"]), measured


def analyse(summary_rows: list[dict[str, str]], profiled_n: int | None, measured: dict,
            peak_gflops: float | None, peak_bandwidth_gbs: float | None) -> list[dict]:
    result = []
    for row in summary_rows:
        scope = row["timing_scope"]
        if scope not in ("cpu_compute", "gpu_kernel"):
            continue  # transfer-inclusive time mixes PCIe traffic into the denominator
        n = int(row["n"])
        tile = int(row["tile"]) if row.get("tile") else None
        name, ai = model_for(row["variant"], n, tile)
        median = float(row["median_ms"])
        record = {
            "variant": row["variant"], "n": n, "threads_actual": row.get("threads_actual", ""),
            "tile": row.get("tile", ""), "timing_scope": scope, "median_ms": median,
            "achieved_gflops": flops(n) / (median * 1e6), "ai_compulsory": flops(n) / compulsory_bytes(n),
            "ai_model": ai, "ai_model_name": name, "measured_dram_bytes": "", "ai_measured_dram": "",
            "measured_l2_bytes": "", "ai_measured_l2": "",
            "bound_at_model_ai_gflops": roof(ai, peak_gflops, peak_bandwidth_gbs),
        }
        metrics = measured.get(row["variant"]) if profiled_n == n else None
        if metrics:
            dram = metrics.get("dram__bytes_read.sum", 0.0) + metrics.get("dram__bytes_write.sum", 0.0)
            if dram > 0:
                record.update(measured_dram_bytes=dram, ai_measured_dram=flops(n) / dram)
            l2 = metrics.get("lts__t_bytes.sum", 0.0)
            if l2 > 0:
                record.update(measured_l2_bytes=l2, ai_measured_l2=flops(n) / l2)
        result.append(record)
    return result


def plot(records: list[dict], output: Path, peak_gflops: float | None, peak_bandwidth_gbs: float | None,
         device: str) -> str:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    if peak_gflops and peak_bandwidth_gbs:
        x = np.logspace(-2, 3, 200)
        ax.plot(x, np.minimum(peak_gflops, x * peak_bandwidth_gbs), color="black", linewidth=1.2,
                label=f"Roof: {peak_bandwidth_gbs:g} GB/s, {peak_gflops:g} GFLOPS")
    markers = {"serial": "s", "omp": "^", "cuda-basic": "o", "cuda-tiled": "D"}
    largest = max((r["n"] for r in records), default=0)
    for variant in ("serial", "omp", "cuda-basic", "cuda-tiled"):
        rows = [r for r in records if r["variant"] == variant and r["n"] == largest]
        if variant == "omp" and rows:
            rows = [max(rows, key=lambda r: int(r["threads_actual"] or 0))]
        for row in rows:
            tag = variant if variant != "omp" else f"omp p={row['threads_actual']}"
            ax.scatter(row["ai_model"], row["achieved_gflops"], marker=markers[variant], s=55,
                       label=f"{tag} (model AI, N={row['n']})")
            if row["ai_measured_dram"] != "":
                ax.scatter(row["ai_measured_dram"], row["achieved_gflops"], marker=markers[variant], s=55,
                           facecolors="none", edgecolors="C3", label=f"{tag} (measured DRAM AI)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Achieved GFLOPS (median)",
           title=f"Roofline view{' - ' + device if device else ''}")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "roofline.png", dpi=160)
    plt.close(fig)
    return "roofline.png"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", required=True, help="summary.csv written by plot_results.py")
    parser.add_argument("--profile-dir", help="profiles directory written by profile_project.py (optional)")
    parser.add_argument("--peak-gflops", type=float, help="Device FP32 peak for the roof (optional)")
    parser.add_argument("--peak-bandwidth-gbs", type=float, help="Device memory bandwidth for the roof (optional)")
    parser.add_argument("--device", default="", help="Label for the plot title")
    parser.add_argument("--output-dir", help="Defaults to the summary's directory")
    args = parser.parse_args()
    try:
        for value in (args.peak_gflops, args.peak_bandwidth_gbs):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Peak values must be finite and positive")
        summary_path = Path(args.summary).resolve()
        with summary_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        profiled_n, measured = load_measured(Path(args.profile_dir).resolve() if args.profile_dir else None)
        records = analyse(rows, profiled_n, measured, args.peak_gflops, args.peak_bandwidth_gbs)
        if not records:
            raise ValueError("Summary has no cpu_compute or gpu_kernel rows")
        output = Path(args.output_dir).resolve() if args.output_dir else summary_path.parent
        output.mkdir(parents=True, exist_ok=True)
        with (output / "arithmetic_intensity.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        figure = plot(records, output, args.peak_gflops, args.peak_bandwidth_gbs, args.device)
        print(f"Wrote arithmetic_intensity.csv and {figure} to {output}"
              f"{'' if measured else ' (analytic intensities only; no Nsight Compute traffic export found)'}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"Roofline analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
