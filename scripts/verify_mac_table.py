#!/usr/bin/env python3
"""Re-measure the "Apple Silicon (M5)" loop-order table and compare it with the claimed numbers.

Every cell is re-run with the project's own cpu_locality_bench (built by
`bash scripts/run_cpu_mac.sh --with-locality --build-only`). Each run validates its
output against an FP64 reference, and the raw timings.csv / validation.json /
metadata.json for every cell are kept under results/verify-table-<stamp>/ so the
table can be traced back to files.

Usage:
  python scripts/verify_mac_table.py                        # all 6 columns x N=256,512,1024
  python scripts/verify_mac_table.py --sizes 256 512        # quicker
  python scripts/verify_mac_table.py --core-run results/cpu-core-mac-...   # also cross-check matmul_bench
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (label, mode, variant, threads, block)
COLUMNS = [
    ("Serial ijk",     "serial", "ijk",     1, None),
    ("Serial ikj",     "serial", "ikj",     1, None),
    ("Serial block32", "serial", "blocked", 1, 32),
    ("OMP4 ijk",       "omp",    "ijk",     4, None),
    ("OMP4 ikj",       "omp",    "ikj",     4, None),
    ("OMP8 ikj",       "omp",    "ikj",     8, None),
]
# Numbers shown in the table being checked (milliseconds).
CLAIMED = {
    256:  {"Serial ijk": 9.72,    "Serial ikj": 1.02,  "Serial block32": 1.96,   "OMP4 ijk": 2.73,   "OMP4 ikj": 0.51,  "OMP8 ikj": 0.37},
    512:  {"Serial ijk": 96.85,   "Serial ikj": 8.04,  "Serial block32": 14.48,  "OMP4 ijk": 20.42,  "OMP4 ikj": 2.85,  "OMP8 ikj": 1.85},
    1024: {"Serial ijk": 1071.02, "Serial ikj": 59.90, "Serial block32": 114.34, "OMP4 ijk": 324.86, "OMP4 ikj": 19.71, "OMP8 ikj": 14.90},
}


def find_binary(requested: str | None) -> Path:
    candidates = [Path(requested)] if requested else [
        ROOT / "build-mac/cpu_locality_bench", ROOT / "build/cpu_locality_bench",
        ROOT / "build-mac/Release/cpu_locality_bench"]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    sys.exit("cpu_locality_bench not found. Build it with:\n"
             "  bash scripts/run_cpu_mac.sh --with-locality --build-only")


def run_cell(binary: Path, out: Path, n: int, mode: str, variant: str, threads: int,
             block: int | None, warmup: int, repeats: int) -> dict:
    cmd = [str(binary), "--mode", mode, "--variant", variant, "--n", str(n),
           "--threads", str(threads), "--warmup", str(warmup), "--repeats", str(repeats),
           "--seed", "42", "--output-dir", str(out)]
    if block:
        cmd += ["--block", str(block)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    if proc.returncode != 0:
        (out / "stderr.txt").write_text(proc.stderr)
        return {"error": proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit {proc.returncode}"}
    with open(out / "timings.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    times = sorted(float(r["compute_ms"]) for r in rows)
    valid = all(r["validation_passed"].lower() == "true" for r in rows)
    q = statistics.quantiles(times, n=4) if len(times) >= 2 else [times[0]] * 3
    actual = {int(r["threads_actual"]) for r in rows}
    return {"median_ms": statistics.median(times), "q1_ms": q[0], "q3_ms": q[2], "trials": len(times),
            "validation_passed": valid, "threads_actual": sorted(actual),
            "max_abs_error": max(float(r["max_abs_error"]) for r in rows)}


def core_layout() -> str:
    """Apple Silicon performance/efficiency core counts via sysctl (empty elsewhere)."""
    if platform.system() != "Darwin":
        return ""
    def sysctl(key: str) -> str:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    parts = []
    for level in ("0", "1"):
        name, count = sysctl(f"hw.perflevel{level}.name"), sysctl(f"hw.perflevel{level}.physicalcpu")
        if name and count:
            parts.append(f"{count} {name}")
    return " + ".join(parts)


def core_run_medians(path: Path) -> dict:
    summary = path / "benchmark/plots/summary.csv"
    if not summary.is_file():
        return {}
    result = {}
    with open(summary, newline="") as fh:
        for r in csv.DictReader(fh):
            label = "Serial ijk" if r["variant"] == "serial" else (
                "OMP4 ijk" if r["variant"] == "omp" and r["threads_requested"] == "4" else None)
            if label:
                result[(int(r["n"]), label)] = float(r["median_ms"])
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--binary")
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tolerance", type=float, default=0.20, help="Relative difference still called a match (default 0.20)")
    p.add_argument("--core-run", help="results/cpu-core-mac-* directory from run_cpu_mac.sh --mode core")
    p.add_argument("--output-dir")
    p.add_argument("--all-threads", type=int, help="Thread count for the 'all cores' column (default: all logical CPUs)")
    a = p.parse_args()

    all_threads = a.all_threads or os.cpu_count() or 1
    if all_threads not in (4, 8):
        COLUMNS.append((f"OMP{all_threads} ikj", "omp", "ikj", all_threads, None))
    cores = core_layout()
    print(f"CPU: {cores or 'unknown layout'}; extra column uses all {all_threads} logical CPUs")

    binary = find_binary(a.binary)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = Path(a.output_dir) if a.output_dir else ROOT / "results" / f"verify-table-{stamp}"
    if root.exists():
        sys.exit(f"Output exists, choose another: {root}")
    root.mkdir(parents=True)
    core = core_run_medians(Path(a.core_run)) if a.core_run else {}

    records = []
    for n in a.sizes:
        for label, mode, variant, threads, block in COLUMNS:
            print(f"  N={n:<5} {label:<15}", end="", flush=True)
            cell = run_cell(binary, root / f"n{n}" / label.replace(" ", "_"), n, mode, variant,
                            threads, block, a.warmup, a.repeats)
            claimed = CLAIMED.get(n, {}).get(label)
            cell.update({"n": n, "column": label, "claimed_ms": claimed})
            if "median_ms" in cell and claimed:
                cell["ratio_measured_over_claimed"] = cell["median_ms"] / claimed
            if (n, label) in core:
                cell["matmul_bench_core_median_ms"] = core[(n, label)]
            records.append(cell)
            print(f" {cell.get('median_ms', float('nan')):10.2f} ms" if "median_ms" in cell else f" ERROR {cell['error']}")

    # ---- report
    def verdict(c: dict) -> str:
        if "error" in c: return "RUN FAILED"
        if not c["validation_passed"]: return "WRONG RESULT"
        if c["claimed_ms"] is None: return "-"
        return "match" if abs(c["ratio_measured_over_claimed"] - 1) <= a.tolerance else "MISMATCH"

    lines = ["| N | Column | Claimed ms | Re-measured median ms (IQR) | Measured/claimed | Valid | Verdict |",
             "|---|---|---|---|---|---|---|"]
    for c in records:
        med = f"{c['median_ms']:.2f} ({c['q1_ms']:.2f}-{c['q3_ms']:.2f})" if "median_ms" in c else "-"
        ratio = f"{c['ratio_measured_over_claimed']:.2f}" if "ratio_measured_over_claimed" in c else "-"
        lines.append(f"| {c['n']} | {c['column']} | {c['claimed_ms'] if c['claimed_ms'] is not None else '-'} | {med} | "
                     f"{ratio} | {c.get('validation_passed', '-')} | {verdict(c)} |")

    lines += ["", "Speedups vs serial ijk, from re-measured medians (claimed in brackets):"]
    for n in a.sizes:
        by = {c["column"]: c for c in records if c["n"] == n and "median_ms" in c}
        base = by.get("Serial ijk")
        if not base: continue
        parts = []
        for label in ["Serial ikj", "OMP8 ikj"] + [c[0] for c in COLUMNS[6:]]:
            if label in by:
                claimed = CLAIMED.get(n, {})
                cs = f" [{claimed['Serial ijk'] / claimed[label]:.1f}x]" if label in claimed else ""
                parts.append(f"{label} {base['median_ms'] / by[label]['median_ms']:.1f}x{cs}")
        lines.append(f"  N={n}: " + ", ".join(parts))

    if core:
        lines += ["", "Cross-check against matmul_bench core run (independent binary, same seed):"]
        for c in records:
            if "matmul_bench_core_median_ms" in c and "median_ms" in c:
                lines.append(f"  N={c['n']} {c['column']}: cpu_locality_bench {c['median_ms']:.2f} ms vs "
                             f"matmul_bench {c['matmul_bench_core_median_ms']:.2f} ms")

    lines.insert(0, f"CPU layout: {cores or 'unknown'}; logical CPUs: {os.cpu_count()}\n")
    report = "\n".join(lines)
    (root / "report.md").write_text(report + "\n")
    (root / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    print("\n" + report)
    print(f"\nEvidence: {root}")
    bad = [c for c in records if verdict(c) in ("RUN FAILED", "WRONG RESULT")]
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
