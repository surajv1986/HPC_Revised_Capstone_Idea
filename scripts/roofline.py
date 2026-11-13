#!/usr/bin/env python3
"""Produce explicitly modeled intensity and strictly matched single-GPU DRAM evidence.

Counter-derived points require a successful, validated single-kernel capture, a
complete read/write pair in byte units, and the same source, binary, input and
device as the benchmark. Missing or rejected counters remain unavailable.
CPU models are exported as context but never compared with a GPU roof.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys

FP32_BYTES = 4
BYTE_UNITS = {"byte": 1.0, "bytes": 1.0, "b": 1.0, "kbyte": 1e3, "mbyte": 1e6,
              "gbyte": 1e9, "kibyte": 1024.0, "mibyte": 1024.0 ** 2, "gibyte": 1024.0 ** 3}
METRICS = {"dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum"}
IDENTITY_FIELDS = ("variant", "n", "tile", "seed", "input_hash", "source_tree_sha256", "binary_sha256", "device_id")
OUTPUT_FIELDS = ("variant", "n", "threads_actual", "tile", "timing_scope", "device_id", "median_ms",
                 "achieved_gflops", "ai_compulsory", "ai_model", "ai_model_name", "measured_dram_bytes",
                 "ai_measured_dram", "measured_l2_bytes", "ai_measured_l2", "measurement_status",
                 "measurement_reason", "bound_at_model_ai_gflops")


def flops(n: int) -> float:
    return 2.0 * n ** 3


def compulsory_bytes(n: int) -> float:
    return 3.0 * FP32_BYTES * n * n


def no_reuse_bytes(n: int) -> float:
    return 2.0 * FP32_BYTES * n ** 3 + FP32_BYTES * n * n


def tiled_bytes(n: int, tile: int) -> float:
    if n < 1 or tile < 1:
        raise ValueError("N and tile must be positive")
    steps = math.ceil(n / tile)
    return 2.0 * FP32_BYTES * tile * tile * steps ** 3 + FP32_BYTES * n * n


def model_for(variant: str, n: int, tile: int | None) -> tuple[str, float]:
    if variant == "cuda-tiled":
        return f"tiled_T{tile or 16}_analytic_load_model", flops(n) / tiled_bytes(n, int(tile or 16))
    return "no_reuse_analytic_load_model", flops(n) / no_reuse_bytes(n)


def roof(ai: float, peak_gflops: float | None, peak_bandwidth_gbs: float | None) -> float | str:
    if peak_gflops is None or peak_bandwidth_gbs is None:
        return ""
    return min(peak_gflops, ai * peak_bandwidth_gbs)


def parse_ncu_details(text: str) -> dict[str, dict]:
    """Parse exactly one selected launch per kernel, rejecting ambiguous metrics.

    Nsight replay passes are acceptable only when exported as one launch ID with
    one value per metric. Repeated rows/launch IDs cannot be silently overwritten.
    """
    header = None
    result: dict[str, dict] = {}
    launches: dict[str, set] = {}
    for values in csv.reader(text.splitlines()):
        values = [v.strip() for v in values]
        if {"ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"}.issubset(values):
            header = values
            continue
        if not header or len(values) != len(header):
            continue
        row = dict(zip(header, values))
        metric = row["Metric Name"]
        if metric not in METRICS:
            continue
        name = row["Kernel Name"]
        marker = "basic_matmul" if "basic_matmul" in name else (
            "tiled_matmul" if "tiled_matmul" in name and "tiled_matmul_rect" not in name else None)
        if not marker:
            continue
        if not row["ID"]:
            raise ValueError("Counter export lacks a selected launch ID")
        launches.setdefault(marker, set()).add(row["ID"])
        if len(launches[marker]) != 1:
            raise ValueError("Counter export contains multiple selected launches")
        unit = row["Metric Unit"].lower()
        if unit not in BYTE_UNITS:
            raise ValueError(f"Unrecognized byte unit for {metric}: {unit!r}")
        value = float(row["Metric Value"].replace(",", "")) * BYTE_UNITS[unit]
        if not math.isfinite(value) or value < 0:
            raise ValueError("Counter traffic must be finite and nonnegative")
        metrics = result.setdefault(marker, {})
        if metric in metrics:
            raise ValueError(f"Repeated metric for selected launch: {metric}")
        metrics[metric] = value
    return result


def selected_device_ids(text: str, marker: str) -> set[int]:
    header = None
    devices = set()
    for values in csv.reader(text.splitlines()):
        values = [v.strip() for v in values]
        if {"ID", "Kernel Name", "Metric Name", "Metric Value"}.issubset(values):
            header = values
            continue
        if not header or len(values) != len(header):
            continue
        row = dict(zip(header, values))
        if marker not in row["Kernel Name"] or row["Metric Name"] not in METRICS:
            continue
        if marker == "tiled_matmul" and "tiled_matmul_rect" in row["Kernel Name"]:
            continue
        value = next((value for key, value in row.items() if re.sub(r"[^a-z]", "", key.lower()) in
                      ("device", "deviceid", "gpuid")), "")
        match = re.fullmatch(r"\s*(\d+)\s*", value) or re.search(r"\((\d+)\)\s*$", value)
        if not match:
            raise ValueError("Selected counter metric lacks an explicit device ordinal")
        devices.add(int(match.group(1)))
    return devices


def load_measured(profile_dir: Path | None) -> tuple[int | None, dict[str, dict]]:
    if profile_dir is None:
        return None, {}
    summary = json.loads((profile_dir / "profile_summary.json").read_text(encoding="utf-8"))
    measured = {}
    for record in summary.get("runs", []):
        if record.get("tool") != "ncu":
            continue
        variant = record.get("variant", "")
        reason = ""
        export = record.get("report_export") or {}
        identity = record.get("identity") or {}
        try:
            if variant not in ("cuda-basic", "cuda-tiled"):
                raise ValueError("Multi-device traffic requires a separate per-device FLOP/traffic contract")
            if record.get("status") != "completed" or record.get("validation_passed") is not True:
                raise ValueError("Parent capture was not completed and numerically validated")
            if record.get("capture_scope") != "kernel" or record.get("launch_count") != 1:
                raise ValueError("Capture must identify one resident-input kernel launch")
            if export.get("status") != "completed":
                raise ValueError("Counter export did not complete")
            if any(identity.get(key) in (None, "") for key in IDENTITY_FIELDS):
                raise ValueError("Capture source/input/device identity is incomplete")
            if identity["variant"] != variant:
                raise ValueError("Capture variant identity disagrees with record")
            marker = "basic_matmul" if variant == "cuda-basic" else "tiled_matmul"
            if record.get("kernel_marker") != marker:
                raise ValueError("Selected kernel does not match the variant")
            relative = Path(export["stdout"])
            export_path = (profile_dir / "ncu" / variant / relative).resolve()
            expected_parent = (profile_dir / "ncu" / variant).resolve()
            if not export_path.is_relative_to(expected_parent):
                raise ValueError("Counter export path escapes its run directory")
            text = export_path.read_text(encoding="utf-8")
            expected_devices = record.get("expected_devices")
            if not isinstance(expected_devices, list) or len(expected_devices) != 1:
                raise ValueError("Capture must identify one expected device ordinal")
            if selected_device_ids(text, marker) != set(expected_devices):
                raise ValueError("Counter export device does not match the captured device")
            metrics = parse_ncu_details(text).get(marker, {})
            if not {"dram__bytes_read.sum", "dram__bytes_write.sum"}.issubset(metrics):
                raise ValueError("Measured DRAM intensity needs both read and write byte counters")
            if metrics["dram__bytes_read.sum"] + metrics["dram__bytes_write.sum"] <= 0:
                raise ValueError("Measured DRAM traffic must be positive")
        except (OSError, KeyError, ValueError) as exc:
            reason = str(exc)
            metrics = {}
        candidate = {"accepted": not reason, "reason": reason, "identity": identity, "metrics": metrics}
        if variant in measured:
            candidate = {"accepted": False, "reason": "Multiple captures for one variant are ambiguous", "identity": {}, "metrics": {}}
        measured[variant] = candidate
    return int(summary["n"]) if summary.get("n") else None, measured


def analyse(summary_rows: list[dict], profiled_n: int | None, measured: dict,
            peak_gflops: float | None, peak_bandwidth_gbs: float | None,
            metadata: dict | None = None, roof_device_id: str = "") -> list[dict]:
    metadata = metadata or {}
    result = []
    for row in summary_rows:
        if row["timing_scope"] not in ("cpu_compute", "gpu_kernel") or row["variant"] == "cuda-multi":
            continue
        n = int(row["n"])
        median = float(row["median_ms"])
        if n < 1 or not math.isfinite(median) or median <= 0:
            raise ValueError("Summary needs positive N and finite positive median times")
        name, ai = model_for(row["variant"], n, int(row["tile"]) if row.get("tile") else None)
        device_id = row.get("device_set_id", "") or row.get("device_id", "")
        record = {"variant": row["variant"], "n": n, "threads_actual": row.get("threads_actual", ""),
                  "tile": row.get("tile", ""), "timing_scope": row["timing_scope"], "device_id": device_id,
                  "median_ms": median, "achieved_gflops": flops(n) / (median * 1e6),
                  "ai_compulsory": flops(n) / compulsory_bytes(n), "ai_model": ai, "ai_model_name": name,
                  "measured_dram_bytes": "", "ai_measured_dram": "", "measured_l2_bytes": "", "ai_measured_l2": "",
                  "measurement_status": "unavailable", "measurement_reason": "No accepted matching counter capture",
                  "bound_at_model_ai_gflops": ""}
        gpu = row["variant"] in ("cuda-basic", "cuda-tiled")
        if gpu and roof_device_id and device_id == roof_device_id:
            record["bound_at_model_ai_gflops"] = roof(ai, peak_gflops, peak_bandwidth_gbs)
        captured = measured.get(row["variant"], {}) if profiled_n == n and gpu else {}
        if captured:
            identity = {"variant": row["variant"], "n": n, "tile": row.get("tile", ""), "seed": row.get("seed", ""),
                        "input_hash": row.get("input_hash", ""), "device_id": device_id,
                        "source_tree_sha256": metadata.get("source_tree", {}).get("sha256", ""),
                        "binary_sha256": metadata.get("binary_sha256", "")}
            actual = captured.get("identity", {})
            matches = all(identity.get(k) not in (None, "") and str(identity[k]) == str(actual.get(k, "")) for k in IDENTITY_FIELDS)
            if captured.get("accepted") and matches:
                metrics = captured["metrics"]
                dram = metrics["dram__bytes_read.sum"] + metrics["dram__bytes_write.sum"]
                record.update(measured_dram_bytes=dram, ai_measured_dram=flops(n) / dram,
                              measurement_status="accepted", measurement_reason="Matched single-launch DRAM byte counters")
                l2 = metrics.get("lts__t_bytes.sum")
                if l2 is not None and l2 > 0:
                    record.update(measured_l2_bytes=l2, ai_measured_l2=flops(n) / l2)
            else:
                record["measurement_reason"] = captured.get("reason") or "Benchmark and capture source/input/device identities do not match"
        result.append(record)
    return result


def plot(records: list[dict], output: Path, peak_gflops: float | None, peak_bandwidth_gbs: float | None,
         device: str, roof_device_id: str = "") -> str:
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(9, 6))
    if peak_gflops and peak_bandwidth_gbs:
        x = np.logspace(-2, 3, 200)
        ax.plot(x, np.minimum(peak_gflops, x * peak_bandwidth_gbs), color="black",
                label=f"DRAM roof, {device or roof_device_id}; ridge {peak_gflops / peak_bandwidth_gbs:g} FLOP/B")
    # Every profiled size remains visible. CPU and different-device points never use this GPU roof.
    for row in records:
        if not row["variant"].startswith("cuda") or (roof_device_id and row["device_id"] != roof_device_id):
            continue
        marker = "o" if row["variant"] == "cuda-basic" else "D"
        tag = f"{row['variant']}, N={row['n']}"
        ax.scatter(row["ai_model"], row["achieved_gflops"], marker=marker, label=tag + " analytic load model")
        if row["measurement_status"] == "accepted":
            ax.scatter(row["ai_measured_dram"], row["achieved_gflops"], marker=marker, facecolors="none",
                       edgecolors="C3", label=tag + " measured DRAM")
    ax.set(xscale="log", yscale="log", xlabel="Arithmetic intensity (FLOP/byte)", ylabel="Benchmark resident-kernel GFLOPS",
           title="Single-GPU DRAM roofline context; analytic loads are not measured traffic")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "roofline.png", dpi=160)
    plt.close(fig)
    return "roofline.png"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--metadata", help="Campaign metadata.json, inferred beside the raw CSV when omitted")
    parser.add_argument("--profile-dir")
    parser.add_argument("--peak-gflops", type=float)
    parser.add_argument("--peak-bandwidth-gbs", type=float)
    parser.add_argument("--device", default="")
    parser.add_argument("--device-id", default="", help="Exact stable single-device identity for this roof")
    parser.add_argument("--peak-source", default="", help="Source of device-specific FP32 and DRAM peak values")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    try:
        supplied = (args.peak_gflops is not None, args.peak_bandwidth_gbs is not None)
        if any(supplied) and (not all(supplied) or not args.device_id or not args.peak_source):
            raise ValueError("A roof requires both peaks, --device-id and --peak-source")
        for value in (args.peak_gflops, args.peak_bandwidth_gbs):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Peak values must be finite and positive")
        source = Path(args.summary).resolve()
        metadata_path = Path(args.metadata).resolve() if args.metadata else source.parent.parent / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        with source.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        n, measured = load_measured(Path(args.profile_dir).resolve() if args.profile_dir else None)
        records = analyse(rows, n, measured, args.peak_gflops, args.peak_bandwidth_gbs, metadata, args.device_id)
        if not records:
            raise ValueError("No supported CPU or single-GPU kernel rows")
        if all(supplied) and not any(r["bound_at_model_ai_gflops"] != "" for r in records):
            raise ValueError("No single-GPU benchmark device matches --device-id")
        output = Path(args.output_dir).resolve() if args.output_dir else source.parent
        output.mkdir(parents=True, exist_ok=True)
        with (output / "arithmetic_intensity.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator="\n"); writer.writeheader(); writer.writerows(records)
        figure = plot(records, output, args.peak_gflops, args.peak_bandwidth_gbs, args.device, args.device_id)
        from common import write_json
        write_json(output / "roofline_manifest.json", {"schema_version": 2, "summary": str(source),
            "metadata": str(metadata_path), "peak_source": args.peak_source, "roof_device_id": args.device_id,
            "peak_gflops": args.peak_gflops, "peak_bandwidth_gbs": args.peak_bandwidth_gbs,
            "ridge_flop_per_byte": args.peak_gflops / args.peak_bandwidth_gbs if all(supplied) else None,
            "measured_points": sum(r["measurement_status"] == "accepted" for r in records),
            "counter_acceptance": measured, "files": ["arithmetic_intensity.csv", figure],
            "note": "CPU models exported without GPU bounds. Multi-device roofline unsupported. Analytic loads are not measured DRAM traffic."})
        print(f"Wrote arithmetic_intensity.csv, {figure} and roofline_manifest.json")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"Roofline analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
