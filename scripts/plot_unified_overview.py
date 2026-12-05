#!/usr/bin/env python3
"""Generate unified cross-platform evaluation charts from committed repo data.

Reads only verified datasets inside this repository:
  - evidence/completion/kaggle-core/core/benchmark/plots/summary.csv (Kaggle Xeon + 1x/2x T4)
  - evidence/cpu-locality/native-20261125/benchmark.csv                (Intel Core i7-12700H)
  - evidence/cpu-locality/apple-silicon-m5-20261125/benchmark.csv       (Apple M5)
  - evidence/gpu-tile-sweep/summary.csv                                 (Laptop RTX 3050 Ti)
  - evidence/tpu-colab/combined_cpu_tpu_summary.csv                     (Colab EPYC 7B13 + TPU v5 lite)
  - docs/final_report/derived_numbers.json                              (Workstation Ryzen 9 7900X + RTX 5060 Ti)

Outputs:
  - docs/final_report/figures/unified_all_platforms_overview.png
  - docs/final_report/figures/unified_scaling_tiling_transfer.png
  - docs/final_report/figures/unified_metrics_audit.json
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "final_report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#b0b0b0",
    "axes.linewidth": 0.85,
    "axes.labelcolor": "#333333",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "text.color": "#1a1a1a",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.65,
    "axes.axisbelow": True,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#dddddd",
    "legend.fontsize": 7.6,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "lines.linewidth": 2.0,
    "lines.markersize": 5.2,
    "savefig.dpi": 220,
})


def load_csv(rel_path: str) -> list[dict[str, str]]:
    with open(ROOT / rel_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gflops(n: int, ms: float) -> float:
    return 2.0 * (n ** 3) / (ms * 1e-3) / 1e9


def locality_medians(rel_path: str) -> dict[tuple, float]:
    buckets: dict[tuple, list[float]] = collections.defaultdict(list)
    for r in load_csv(rel_path):
        blk = int(r["block"]) if r["variant"] == "blocked" else 0
        key = (r["mode"], r["variant"], int(r["n"]), blk, int(r["threads_actual"]))
        buckets[key].append(float(r["compute_ms"]))
    return {k: st.median(v) for k, v in buckets.items()}


def main() -> None:
    core = load_csv("evidence/completion/kaggle-core/core/benchmark/plots/summary.csv")
    i7 = locality_medians("evidence/cpu-locality/native-20261125/benchmark.csv")
    m5 = locality_medians("evidence/cpu-locality/apple-silicon-m5-20261125/benchmark.csv")
    ts = load_csv("evidence/gpu-tile-sweep/summary.csv")
    colab = load_csv("evidence/tpu-colab/combined_cpu_tpu_summary.csv")
    dn = json.loads((ROOT / "docs" / "final_report" / "derived_numbers.json").read_text(encoding="utf-8"))

    def cget(variant: str, n: int, scope: str, thr: int | None = None) -> dict[str, str]:
        for r in core:
            if (
                r["variant"] == variant
                and int(r["n"]) == n
                and r["timing_scope"] == scope
                and (thr is None or r["threads_actual"] == str(thr))
            ):
                return r
        raise KeyError((variant, n, scope, thr))

    def colget(variant: str, n: int, thr: int | None = None) -> dict[str, str] | None:
        matches = [
            r for r in colab
            if r["variant"] == variant
            and int(r["n"]) == n
            and (thr is None or r["threads_or_cores"] == str(thr))
        ]
        return matches[0] if matches else None

    def tsget(n: int, tile: int, scope: str) -> dict[str, str]:
        return next(
            r for r in ts
            if int(r["n"]) == n and int(r["tile"]) == tile and r["timing_scope"] == scope
        )

    audit: dict[str, object] = {}

    # =========================================================================
    # FIGURE 1: Unified All-Platforms Overview (2x2)
    # =========================================================================
    fig, axs = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.suptitle(
        "Dense FP32 Matrix Multiplication (C = A × B): Complete Cross-Platform Evaluation",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.958,
        "Verified from committed repo evidence across 5 CPUs (Xeon, i7-12700H, Apple M5, EPYC 7B13, Ryzen 9 7900X), "
        "4 GPU configs (RTX 3050 Ti, 1× T4, 2× T4 Multi-GPU, RTX 5060 Ti), and Cloud TPU v5 lite",
        ha="center",
        fontsize=8.8,
        color="#555555",
    )

    # --- Panel A: All 5 CPU Platforms (log-log ms) ---
    ax = axs[0, 0]
    ns_4 = [256, 512, 1024, 2048]
    ns_5 = [256, 512, 1024, 2048, 4096]
    ns_i7 = [256, 512, 1024]
    ns_ryzen = [512, 1024, 2048]

    cpu_series = [
        ("Kaggle Xeon · Serial ijk (1T)", ns_4, [float(cget("serial", n, "cpu_compute")["median_ms"]) for n in ns_4], "#1f4e78", "--", "o", 1.6),
        ("Kaggle Xeon · Best OMP ijk (4T/2T@1024)", ns_4, [min(float(cget("omp", n, "cpu_compute", t)["median_ms"]) for t in (1, 2, 4)) for n in ns_4], "#4a7ebb", "-", "s", 1.8),
        ("i7-12700H (Win) · Serial ijk (1T)", ns_i7, [i7[("serial", "ijk", n, 0, 1)] for n in ns_i7], "#c0392b", "--", "v", 1.5),
        ("i7-12700H (Win) · Best OMP ikj (6T)", ns_i7, [i7[("omp", "ikj", n, 0, 6)] for n in ns_i7], "#e74c3c", "-", "^", 2.1),
        ("Apple M5 (macOS) · Serial ijk (1T)", ns_4, [m5[("serial", "ijk", n, 0, 1)] for n in ns_4], "#7d3c98", "--", "d", 1.5),
        ("Apple M5 (macOS) · OMP ikj (8T)", ns_4, [m5[("omp", "ikj", n, 0, 8)] for n in ns_4], "#9b59b6", "-", "D", 2.1),
        ("Colab EPYC 7B13 · Best OMP blocked", ns_5, [min(float(r["median_ms"]) for r in colab if r["platform"] == "CPU" and int(r["n"]) == n and r["variant"].startswith("omp")) for n in ns_5], "#d68910", "-", "P", 2.0),
        ("Ryzen 9 7900X · OMP ikj (12T)", ns_ryzen, [dn["cx"][f"ladder-omp-ikj-n{n}-p12"] for n in ns_ryzen], "#117864", "-", "X", 2.1),
        ("Ryzen 9 7900X · OpenBLAS (16T)", ns_4[1:] + [4096], [dn["openblas"][f"16|{n}"] for n in [512, 1024, 2048, 4096]], "#1abc9c", ":", "*", 2.4),
    ]
    for lab, xs, ys, col, ls, mk, lw in cpu_series:
        ax.plot(xs, ys, label=lab, color=col, linestyle=ls, marker=mk, linewidth=lw)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns_5)
    ax.set_xticklabels([str(n) for n in ns_5])
    ax.set_title("A. All 5 CPU Platforms: Naive ijk vs Optimized OpenMP & OpenBLAS")
    ax.set_xlabel("Matrix dimension N")
    ax.set_ylabel("Median compute time (ms, log)")
    ax.legend(loc="upper left", ncol=1, fontsize=7.0)

    # --- Panel B: All GPUs, Multi-GPU & TPU Accelerators (log-log ms) ---
    ax = axs[0, 1]
    gx = dn["gx_kernels"]
    cb = dn["cublas"]

    accel_series = [
        ("Kaggle 1× T4 · Basic CUDA (kernel)", ns_4, [float(cget("cuda-basic", n, "gpu_kernel")["median_ms"]) for n in ns_4], "#7f8c8d", "--", "o", 1.7),
        ("Kaggle 1× T4 · Tiled 16×16 (kernel)", ns_4, [float(cget("cuda-tiled", n, "gpu_kernel")["median_ms"]) for n in ns_4], "#2980b9", "-", "s", 2.1),
        ("Kaggle 1× T4 · Tiled 16×16 (offload)", ns_4, [float(cget("cuda-tiled", n, "gpu_transfer_inclusive")["median_ms"]) for n in ns_4], "#2980b9", ":", "s", 1.7),
        ("Kaggle 2× T4 Multi-GPU (resident makespan)", ns_4, [float(cget("cuda-multi", n, "gpu_resident_makespan")["median_ms"]) for n in ns_4], "#e74c3c", "-", "D", 2.3),
        ("Local RTX 3050 Ti · Tiled 16×16 (kernel)", ns_i7, [float(tsget(n, 16, "gpu_kernel")["median_ms"]) for n in ns_i7], "#e67e22", "-", "^", 2.1),
        ("RTX 5060 Ti · Tiled 16×16 (kernel, Dec 4)", ns_5, [gx[f"cuda-tiled-n{n}-tile16"][0] for n in ns_5], "#8e44ad", "-", "P", 2.1),
        ("RTX 5060 Ti · cuBLAS SGEMM (resident)", ns_5, [cb[f"{n}|resident"] for n in ns_5], "#6c3483", "-.", "*", 2.2),
        ("Colab TPU v5 lite · FP32 Highest (resident)", ns_5, [float(colget("tpu-single-resident-fp32", n)["median_ms"]) for n in ns_5], "#1e8449", "-", "o", 2.2),
        ("Colab TPU v5 lite · E2E Offload (FP32)", ns_5, [float(colget("tpu-single-e2e-offload", n)["median_ms"]) for n in ns_5], "#27ae60", ":", "o", 1.8),
        ("Colab TPU v5 lite · BF16 MXU (resident)", ns_5, [float(colget("tpu-single-resident-bf16", n)["median_ms"]) for n in ns_5], "#0e6251", "--", "v", 1.8),
    ]
    for lab, xs, ys, col, ls, mk, lw in accel_series:
        ax.plot(xs, ys, label=lab, color=col, linestyle=ls, marker=mk, linewidth=lw)
    ax.annotate(
        "2×T4 wins\n@1024 (1.84×)",
        xy=(1024, 2.144),
        xytext=(1160, 0.045),
        fontsize=7.3,
        color="#c0392b",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.0},
    )
    ax.annotate(
        "2×T4 straggler\n@2048 (0.85×)",
        xy=(2048, 22.340),
        xytext=(1280, 62.0),
        fontsize=7.3,
        color="#c0392b",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.0},
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns_5)
    ax.set_xticklabels([str(n) for n in ns_5])
    ax.set_title("B. All GPU, Multi-GPU & TPU Runs (Resident Kernel vs Offload)")
    ax.set_xlabel("Matrix dimension N")
    ax.set_ylabel("Median time per product (ms, log)")
    ax.legend(loc="upper left", ncol=1, fontsize=6.9)

    # --- Panel C: Full Cross-Platform Compute Throughput (GFLOP/s, log) ---
    ax = axs[1, 0]
    tpu_fp32_4096 = float(colget("tpu-single-resident-fp32", 4096)["gflops"])
    tpu_bf16_4096 = float(colget("tpu-single-resident-bf16", 4096)["gflops"])
    multi_t4_1024_gf = float(cget("cuda-multi", 1024, "gpu_resident_makespan")["gflops"])
    t4_basic_2048_gf = float(cget("cuda-basic", 2048, "gpu_kernel")["gflops"])
    t4_tiled_2048_gf = float(cget("cuda-tiled", 2048, "gpu_kernel")["gflops"])
    rtx3050_1024_gf = float(tsget(1024, 16, "gpu_kernel")["gflops"])
    rtx5060_4096_gf = gflops(4096, gx["cuda-tiled-n4096-tile16"][0])
    ipl_l4_gf = dn["throughput"]["RTX 5060 Ti \u00b7 register-tiled CUDA kernel (IPL L4)"]
    cublas_4096_gf = gflops(4096, cb["4096|resident"])
    openblas_4096_gf = gflops(4096, dn["openblas"]["16|4096"])

    bars = [
        ("Kaggle Xeon · Serial ijk (N=2048)", float(cget("serial", 2048, "cpu_compute")["gflops"]), "CPU"),
        ("i7-12700H · Serial ikj (N=1024)", gflops(1024, i7[("serial", "ikj", 1024, 0, 1)]), "CPU"),
        ("i7-12700H · OMP ikj 6T (N=1024)", gflops(1024, i7[("omp", "ikj", 1024, 0, 6)]), "CPU"),
        ("EPYC 7B13 · OMP b64 8T (N=1024)", float(colget("omp-blocked-b64", 1024, 8)["gflops"]), "CPU"),
        ("Apple M5 · OMP ikj 8T (N=1024)", gflops(1024, m5[("omp", "ikj", 1024, 0, 8)]), "CPU"),
        ("Ryzen 9 7900X · OMP ikj 12T (N=2048)", gflops(2048, dn["cx"]["ladder-omp-ikj-n2048-p12"]), "CPU"),
        ("Ryzen 9 7900X · OMP+SIMD L3 (IPL)", dn["throughput"]["Ryzen 9 7900X \u00b7 OpenMP + SIMD tiled, 16 threads (IPL)"], "CPU"),
        ("Ryzen 9 7900X · OpenBLAS 16T (N=4096)", openblas_4096_gf, "LIB"),
        ("Tesla T4 · Basic CUDA (N=2048)", t4_basic_2048_gf, "GPU"),
        ("RTX 3050 Ti · Tiled 16×16 (N=1024)", rtx3050_1024_gf, "GPU"),
        ("Tesla T4 · Tiled 16×16 (N=2048)", t4_tiled_2048_gf, "GPU"),
        ("2× Tesla T4 · Multi-GPU (N=1024)", multi_t4_1024_gf, "MGPU"),
        ("RTX 5060 Ti · Tiled 16×16 (N=4096)", rtx5060_4096_gf, "GPU"),
        ("RTX 5060 Ti · Register-tiled L4 (IPL)", ipl_l4_gf, "GPU"),
        ("RTX 5060 Ti · cuBLAS SGEMM (N=4096)", cublas_4096_gf, "LIB"),
        ("TPU v5 lite · FP32 Highest (N=4096)", tpu_fp32_4096, "TPU"),
        ("TPU v5 lite · BF16 MXU* (N=4096)", tpu_bf16_4096, "TPU"),
    ]
    cat_color = {
        "CPU": "#2874a6",
        "GPU": "#d35400",
        "MGPU": "#c0392b",
        "LIB": "#7d3c98",
        "TPU": "#1e8449",
    }
    y_pos = np.arange(len(bars))
    vals = [v for _, v, _ in bars]
    cols = [cat_color[k] for _, _, k in bars]
    ax.barh(y_pos, vals, height=0.68, color=cols)
    for idx, val in enumerate(vals):
        lbl = f"{val:,.0f}" if val >= 100 else f"{val:.2f}"
        ax.text(val * 1.14, idx, lbl, va="center", fontsize=7.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([name for name, _, _ in bars], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.1, 2.5e6)
    ax.set_title("C. Compute Throughput Across All Platforms (*BF16 exceeds 1e-3 FP32 tol)")
    ax.set_xlabel("Resident / Compute-only throughput (GFLOP/s, log)")
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Patch(color="#2874a6", label="CPU (custom)"),
            Patch(color="#d35400", label="1× GPU (custom)"),
            Patch(color="#c0392b", label="2× GPU makespan"),
            Patch(color="#7d3c98", label="Vendor BLAS"),
            Patch(color="#1e8449", label="TPU v5 lite (XLA)"),
        ],
        loc="upper right",
        fontsize=7.2,
    )

    # --- Panel D: Strictly Matched Same-Host / Same-Session Speedups ---
    ax = axs[1, 1]
    sp_labels = [
        "i7-12700H ikj/ijk (1T, N=1024)",
        "Apple M5 ikj/ijk (1T, N=2048)",
        "Colab EPYC ikj/ijk (1T, N=2048)",
        "Ryzen 9 ikj/ijk (1T, N=2048)",
        "Kaggle Xeon OMP4/Serial (N=2048)",
        "i7-12700H OMP6 ikj/ijk (N=1024)",
        "Apple M5 OMP8 ikj/ijk (N=2048)",
        "Ryzen 9 OMP12 ikj/ijk (N=2048)",
        "Kaggle T4 Basic/Tiled (N=2048)",
        "5060 Ti Basic/Tiled (N=4096, Dec 4)",
        "2×T4 vs 1×T4 Resident (N=256)",
        "2×T4 vs 1×T4 Resident (N=1024)",
        "2×T4 vs 1×T4 Resident (N=2048)",
    ]
    sp_vals = [
        i7[("serial", "ijk", 1024, 0, 1)] / i7[("serial", "ikj", 1024, 0, 1)],
        m5[("serial", "ijk", 2048, 0, 1)] / m5[("serial", "ikj", 2048, 0, 1)],
        float(colget("serial-ijk", 2048)["median_ms"]) / float(colget("serial-ikj", 2048)["median_ms"]),
        dn["cx"]["ladder-serial-ijk-n2048-p1"] / dn["cx"]["ladder-serial-ikj-n2048-p1"],
        float(cget("serial", 2048, "cpu_compute")["median_ms"]) / float(cget("omp", 2048, "cpu_compute", 4)["median_ms"]),
        i7[("serial", "ijk", 1024, 0, 1)] / i7[("omp", "ikj", 1024, 0, 6)],
        m5[("serial", "ijk", 2048, 0, 1)] / m5[("omp", "ikj", 2048, 0, 8)],
        dn["cx"]["ladder-serial-ijk-n2048-p1"] / dn["cx"]["ladder-omp-ikj-n2048-p12"],
        float(cget("cuda-basic", 2048, "gpu_kernel")["median_ms"]) / float(cget("cuda-tiled", 2048, "gpu_kernel")["median_ms"]),
        gx["cuda-basic-n4096-tile16"][0] / gx["cuda-tiled-n4096-tile16"][0],
        float(cget("cuda-tiled", 256, "gpu_resident_makespan")["median_ms"]) / float(cget("cuda-multi", 256, "gpu_resident_makespan")["median_ms"]),
        float(cget("cuda-tiled", 1024, "gpu_resident_makespan")["median_ms"]) / float(cget("cuda-multi", 1024, "gpu_resident_makespan")["median_ms"]),
        float(cget("cuda-tiled", 2048, "gpu_resident_makespan")["median_ms"]) / float(cget("cuda-multi", 2048, "gpu_resident_makespan")["median_ms"]),
    ]
    sp_cols = (
        ["#3498db"] * 4
        + ["#1b4f72"] * 4
        + ["#e67e22"] * 2
        + ["#c0392b", "#27ae60", "#c0392b"]
    )
    y_sp = np.arange(len(sp_labels))
    ax.barh(y_sp, sp_vals, height=0.66, color=sp_cols)
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=0.95)
    for idx, val in enumerate(sp_vals):
        lbl = f"{val:.0f}×" if val >= 50 else f"{val:.2f}×"
        if val < 1.0:
            ax.text(val * 0.90, idx, lbl, va="center", ha="right", fontsize=7.2)
        else:
            ax.text(val * 1.12, idx, lbl, va="center", ha="left", fontsize=7.2)
    ax.set_xscale("log")
    ax.set_xlim(0.28, 950)
    ax.set_yticks(y_sp)
    ax.set_yticklabels(sp_labels, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_title("D. Controlled Same-Host / Same-Session Speedups (Valid Ratios Only)")
    ax.set_xlabel("Speedup over matched baseline (×, log; dashed = 1.0× parity)")
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            Patch(color="#3498db", label="CPU Loop Interchange (1T)"),
            Patch(color="#1b4f72", label="CPU Best OpenMP vs ijk"),
            Patch(color="#e67e22", label="GPU Shared Tiling (1 GPU)"),
            Patch(color="#27ae60", label="2×T4 speedup (>1×)"),
            Patch(color="#c0392b", label="2×T4 slowdown (<1×)"),
        ],
        loc="lower right",
        fontsize=6.8,
    )

    fig.tight_layout(rect=[0, 0.01, 1, 0.945])
    out1 = OUT_DIR / "unified_all_platforms_overview.png"
    fig.savefig(out1, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    audit["bars_throughput"] = [(n, round(v, 3)) for n, v, _ in bars]
    audit["same_host_speedups"] = [(l.replace("\n", " "), round(v, 4)) for l, v in zip(sp_labels, sp_vals)]

    # =========================================================================
    # FIGURE 2: Unified Scaling, Tile Width & Transfer Overhead Deep-Dive (1x3)
    # =========================================================================
    fig, axs = plt.subplots(1, 3, figsize=(16.0, 5.2))
    fig.suptitle(
        "Cross-Platform Strong Scaling Efficiency, CUDA Tile Sensitivity & Transfer Share",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel A: Strong Scaling Efficiency (%) Across CPUs & 2x T4 ---
    ax = axs[0]
    # All efficiencies computed strictly as (own 1-worker time) / (P * T_P) * 100
    ryzen_t = [1, 2, 4, 8, 12, 16]
    ryzen_base = dn["cx"]["ladder-serial-ikj-n2048-p1"]
    ryzen_eff = [100.0] + [100.0 * (ryzen_base / (t * dn["cx"][f"ladder-omp-ikj-n2048-p{t}"])) for t in ryzen_t[1:]]

    i7_t = [1, 2, 4, 6]
    i7_base = i7[("serial", "ikj", 1024, 0, 1)]
    i7_eff = [100.0 * (i7_base / (t * i7[("omp", "ikj", 1024, 0, t)])) for t in i7_t]

    m5_t = [1, 2, 4, 8]
    m5_base = m5[("serial", "ikj", 2048, 0, 1)]
    m5_eff = [100.0 * (m5_base / (t * m5[("omp", "ikj", 2048, 0, t)])) for t in m5_t]

    epyc_t = [1, 2, 4, 8, 16, 24]
    epyc_base = float(colget("serial-ikj", 2048)["median_ms"])
    epyc_eff = [100.0 * (epyc_base / (t * float(colget("omp-ikj", 2048, t)["median_ms"]))) for t in epyc_t]

    xeon_t = [1, 2, 4]
    xeon_base = float(cget("serial", 1024, "cpu_compute")["median_ms"])
    xeon_eff = [100.0 * (xeon_base / (t * float(cget("omp", 1024, "cpu_compute", t)["median_ms"]))) for t in xeon_t]

    ax.axhline(100, color="#444444", linestyle="--", linewidth=1.0, label="Ideal linear scaling (100%)")
    ax.plot(ryzen_t, ryzen_eff, "-o", color="#117864", label="Ryzen 9 7900X · ikj (N=2048)")
    ax.plot(i7_t, i7_eff, "-^", color="#e74c3c", label="i7-12700H · ikj (N=1024)")
    ax.plot(m5_t, m5_eff, "-D", color="#9b59b6", label="Apple M5 (4P+6E) · ikj (N=2048)")
    ax.plot(epyc_t, epyc_eff, "-P", color="#d68910", label="Colab EPYC 7B13 · ikj (N=2048)")
    ax.plot(xeon_t, xeon_eff, "-s", color="#2874a6", label="Kaggle Xeon · ijk (N=1024)")

    # Plot 2x T4 GPU efficiency markers cleanly at P=2
    eff_2gpu_1024 = 100.0 * (float(cget("cuda-tiled", 1024, "gpu_resident_makespan")["median_ms"]) / (2 * float(cget("cuda-multi", 1024, "gpu_resident_makespan")["median_ms"])))
    eff_2gpu_2048 = 100.0 * (float(cget("cuda-tiled", 2048, "gpu_resident_makespan")["median_ms"]) / (2 * float(cget("cuda-multi", 2048, "gpu_resident_makespan")["median_ms"])))
    ax.scatter([2], [eff_2gpu_1024], color="#27ae60", s=70, zorder=5, edgecolor="black", label=f"2×T4 GPU N=1024 ({eff_2gpu_1024:.0f}%)")
    ax.scatter([2], [eff_2gpu_2048], color="#c0392b", marker="X", s=75, zorder=5, edgecolor="black", label=f"2×T4 GPU N=2048 ({eff_2gpu_2048:.0f}%)")

    ax.axvline(12, color="#aaaaaa", linestyle=":", linewidth=1.1)
    ax.text(12.3, 24, "12 phys cores\n(Ryzen / EPYC)", fontsize=7.2, color="#555555")
    ax.set_xticks([1, 2, 4, 6, 8, 12, 16, 24])
    ax.set_ylim(0, 128)
    ax.set_title("A. Strong Scaling Parallel Efficiency Across All Hosts")
    ax.set_xlabel("Threads or active GPUs (P)")
    ax.set_ylabel("Parallel efficiency = Speedup / P (%)")
    ax.legend(loc="upper right", fontsize=6.8)

    # --- Panel B: CUDA Tile Width Sweep (RTX 3050 Ti vs RTX 5060 Ti) ---
    ax = axs[1]
    tiles = [8, 16, 32]
    r3050_1024 = [float(tsget(1024, t, "gpu_kernel")["gflops"]) for t in tiles]
    r5060_1024 = [gflops(1024, gx[f"cuda-tiled-n1024-tile{t}"][0]) for t in tiles]
    r5060_2048 = [gflops(2048, gx[f"cuda-tiled-n2048-tile{t}"][0]) for t in tiles]

    x = np.arange(len(tiles))
    w = 0.26
    ax.bar(x - w, r3050_1024, w, color="#e67e22", label="Local RTX 3050 Ti (N=1024)")
    ax.bar(x, r5060_1024, w, color="#8e44ad", label="RTX 5060 Ti (N=1024, Dec 4)")
    ax.bar(x + w, r5060_2048, w, color="#2980b9", label="RTX 5060 Ti (N=2048, Dec 4)")
    for xi, (a, b, c_val) in enumerate(zip(r3050_1024, r5060_1024, r5060_2048)):
        ax.text(xi - w, a + 35, f"{a:.0f}", ha="center", fontsize=7.2)
        ax.text(xi, b + 35, f"{b:.0f}", ha="center", fontsize=7.2)
        ax.text(xi + w, c_val + 35, f"{c_val:.0f}", ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(["8 × 8\n(64 thr, 0.5 KiB)", "16 × 16\n(256 thr, 2 KiB)", "32 × 32\n(1024 thr, 8 KiB)"])
    ax.set_ylim(0, 2600)
    ax.set_title("B. Tile-Width Trade-off: Laptop GPU vs Workstation GPU")
    ax.set_xlabel("CUDA thread-block tile width")
    ax.set_ylabel("Resident kernel throughput (GFLOP/s)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.3)

    # --- Panel C: Resident Compute Share vs Remaining E2E Offload Cost ---
    ax = axs[2]
    off_items = [
        ("RTX 3050 Ti (N=256)", float(tsget(256, 16, "gpu_kernel")["median_ms"]), float(tsget(256, 16, "gpu_transfer_inclusive")["median_ms"])),
        ("RTX 3050 Ti (N=1024)", float(tsget(1024, 16, "gpu_kernel")["median_ms"]), float(tsget(1024, 16, "gpu_transfer_inclusive")["median_ms"])),
        ("1× Tesla T4 (N=256)", float(cget("cuda-tiled", 256, "gpu_kernel")["median_ms"]), float(cget("cuda-tiled", 256, "gpu_transfer_inclusive")["median_ms"])),
        ("1× Tesla T4 (N=1024)", float(cget("cuda-tiled", 1024, "gpu_kernel")["median_ms"]), float(cget("cuda-tiled", 1024, "gpu_transfer_inclusive")["median_ms"])),
        ("1× Tesla T4 (N=2048)", float(cget("cuda-tiled", 2048, "gpu_kernel")["median_ms"]), float(cget("cuda-tiled", 2048, "gpu_transfer_inclusive")["median_ms"])),
        ("2× Tesla T4 (N=1024)", float(cget("cuda-multi", 1024, "gpu_resident_makespan")["median_ms"]), float(cget("cuda-multi", 1024, "gpu_transfer_inclusive")["median_ms"])),
        ("2× Tesla T4 (N=2048)", float(cget("cuda-multi", 2048, "gpu_resident_makespan")["median_ms"]), float(cget("cuda-multi", 2048, "gpu_transfer_inclusive")["median_ms"])),
        ("RTX 5060 Ti Tiled (N=1024)", gx["cuda-tiled-n1024-tile16"][0], gx["cuda-tiled-n1024-tile16"][1]),
        ("RTX 5060 Ti Tiled (N=4096)", gx["cuda-tiled-n4096-tile16"][0], gx["cuda-tiled-n4096-tile16"][1]),
        ("RTX 5060 Ti cuBLAS (N=4096)", cb["4096|resident"], cb["4096|with_copies"]),
        ("TPU v5 lite FP32 (N=1024)", float(colget("tpu-single-resident-fp32", 1024)["median_ms"]), float(colget("tpu-single-e2e-offload", 1024)["median_ms"])),
        ("TPU v5 lite FP32 (N=4096)", float(colget("tpu-single-resident-fp32", 4096)["median_ms"]), float(colget("tpu-single-e2e-offload", 4096)["median_ms"])),
    ]
    comp_pct = [min(100.0, 100.0 * kern / tot) for _, kern, tot in off_items]
    ovh_pct = [100.0 - c for c in comp_pct]
    y_o = np.arange(len(off_items))
    ax.barh(y_o, comp_pct, height=0.65, color="#2471a3", label="Resident compute share (separate Scope 1)")
    ax.barh(y_o, ovh_pct, left=comp_pct, height=0.65, color="#f39c12", alpha=0.85, label="Host copy + sync remainder (E2E Scope 2)")
    for idx, ((_, kern, tot), cp) in enumerate(zip(off_items, comp_pct)):
        ax.text(50.0, idx, f"{cp:.0f}% ({kern:.2f} / {tot:.2f} ms)", ha="center", va="center", fontsize=6.7, color="#111111", fontweight="bold")
    ax.set_yticks(y_o)
    ax.set_yticklabels([lbl for lbl, _, _ in off_items], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("C. Compute vs Transfer/Dispatch Remainder Across Accelerators")
    ax.set_xlabel("Share of complete transfer-inclusive E2E operation (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=7.2)

    fig.tight_layout(rect=[0, 0.08, 1, 0.935])
    out2 = OUT_DIR / "unified_scaling_tiling_transfer.png"
    fig.savefig(out2, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    audit["tile_sweep_gflops"] = {
        "rtx3050ti_1024": [round(v, 2) for v in r3050_1024],
        "rtx5060ti_1024": [round(v, 2) for v in r5060_1024],
        "rtx5060ti_2048": [round(v, 2) for v in r5060_2048],
    }
    audit["offload_compute_share_pct"] = [(lbl, round(cp, 2)) for (lbl, _, _), cp in zip(off_items, comp_pct)]
    (OUT_DIR / "unified_metrics_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Generated:", out1)
    print("Generated:", out2)
    print("Audit JSON:", OUT_DIR / "unified_metrics_audit.json")


if __name__ == "__main__":
    main()
