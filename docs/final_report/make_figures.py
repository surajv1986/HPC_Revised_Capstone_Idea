"""Rebuild every figure of the final report from the retained CSV evidence.
Run from the repository root:  python docs/final_report/make_figures.py
"""
import csv, json, statistics as st, collections
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 200, "figure.dpi": 100,
})
NUM = {}

# Result folders that are git-ignored have a tracked copy under evidence/; use it when the original is absent.
FALLBACK = (("experiments/ipl_auction_matchups/results/pinned/L4/", "evidence/applications-workstation/ipl/pinned-L4/"),
            ("experiments/ipl_auction_matchups/results/pinned/L5/", "evidence/applications-workstation/ipl/pinned-L5/"),
            ("experiments/ipl_auction_matchups/results/", "evidence/applications-workstation/ipl/"),
            ("experiments/pointcloud_icp/results/", "evidence/applications-workstation/icp/"),
            ("results/ws-core/plots/", "evidence/workstation-core-20261203/core/"))

def resolve(p):
    q = ROOT / p
    if q.exists():
        return q
    for old, new in FALLBACK:
        if str(p).startswith(old) and (ROOT / (new + str(p)[len(old):])).exists():
            return ROOT / (new + str(p)[len(old):])
    return q

def rows(p):
    with open(resolve(p), newline="") as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def fmt(v):
    if v >= 1000: return f"{v:,.0f}"
    if v >= 100: return f"{v:.0f}"
    if v >= 10: return f"{v:.1f}"
    if v >= 1: return f"{v:.2f}"
    return f"{v:.3f}"

# ---------------------------------------------------------------- core (Kaggle, 2x T4)
core = rows("evidence/completion/kaggle-core/core/benchmark/plots/summary.csv")
def cget(variant, n, scope, thr=None):
    for r in core:
        if r["variant"] == variant and int(r["n"]) == n and r["timing_scope"] == scope and (thr is None or r["threads_actual"] == str(thr)):
            return r
    raise KeyError((variant, n, scope, thr))
NS = [256, 512, 1024, 2048]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
series = [("Serial ijk (1 CPU)", "serial", "cpu_compute", 1), ("OpenMP, 4 threads", "omp", "cpu_compute", 4),
          ("Basic CUDA, 1 T4", "cuda-basic", "gpu_transfer_inclusive", None),
          ("Tiled CUDA, 1 T4", "cuda-tiled", "gpu_transfer_inclusive", None),
          ("Tiled CUDA, 2 T4s", "cuda-multi", "gpu_transfer_inclusive", None)]
for i, (lab, v, sc, th) in enumerate(series):
    y = [float(cget(v, n, sc, th)["median_ms"]) for n in NS]
    lo = [float(cget(v, n, sc, th)["median_ms"]) - float(cget(v, n, sc, th)["q1_ms"]) for n in NS]
    hi = [float(cget(v, n, sc, th)["q3_ms"]) - float(cget(v, n, sc, th)["median_ms"]) for n in NS]
    ax.errorbar(NS, y, yerr=[lo, hi], color=C[i], marker="o", label=lab, capsize=2, elinewidth=1)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels(NS)
ax.set_xlabel("Matrix dimension N"); ax.set_ylabel("Median time per product (ms, log)")
ax.legend(loc="upper left", ncol=2)
save(fig, "fig01_core_runtime.png")

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.3, 1, 1.3]})
ax = axs[0]
w = 0.38
for j, th in enumerate((2, 4)):
    y = [float(cget("serial", n, "cpu_compute")["median_ms"]) / float(cget("omp", n, "cpu_compute", th)["median_ms"]) for n in NS]
    b = ax.bar([i + (j - 0.5) * w for i in range(4)], y, w - 0.04, color=C[j], label=f"{th} threads")
    for i, v in enumerate(y): ax.text(i + (j - 0.5) * w, v + 0.05, f"{v:.2f}", ha="center", fontsize=6.3)
    NUM[f"core_omp{th}_speedup"] = dict(zip(NS, y))
ax.axhline(1, color=INK2, lw=0.8, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(NS)
ax.set_title("OpenMP vs serial"); ax.set_ylabel("Speed-up (×)"); ax.set_xlabel("N"); ax.legend(loc="upper right"); ax.set_ylim(0, 3.6)
ax = axs[1]
y = [float(cget("cuda-basic", n, "gpu_kernel")["median_ms"]) / float(cget("cuda-tiled", n, "gpu_kernel")["median_ms"]) for n in NS]
ax.bar(range(4), y, 0.6, color=C[0])
for i, v in enumerate(y): ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=7)
NUM["core_tiling_speedup"] = dict(zip(NS, y))
ax.axhline(1, color=INK2, lw=0.8, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(NS); ax.set_ylim(0, 2.8)
ax.set_title("Tiled vs basic kernel"); ax.set_xlabel("N")
ax = axs[2]
for j, (sc, lab) in enumerate((("gpu_resident_makespan", "Resident"), ("gpu_transfer_inclusive", "With copies"))):
    y = [float(cget("cuda-tiled", n, sc)["median_ms"]) / float(cget("cuda-multi", n, sc)["median_ms"]) for n in NS]
    ax.bar([i + (j - 0.5) * w for i in range(4)], y, w - 0.04, color=C[j], label=lab)
    for i, v in enumerate(y): ax.text(i + (j - 0.5) * w, v + 0.04, f"{v:.2f}", ha="center", fontsize=6.3)
    NUM[f"core_2gpu_{sc}"] = dict(zip(NS, y))
ax.axhline(1, color=INK2, lw=0.8, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(NS); ax.set_ylim(0, 2.4)
ax.set_title("Two T4s vs one T4"); ax.set_xlabel("N"); ax.legend(loc="upper left")
save(fig, "fig02_core_speedups.png")

# ---------------------------------------------------------------- CPU locality (i7-12700H)
loc = collections.defaultdict(list)
for r in rows("evidence/cpu-locality/native-20261125/benchmark.csv"):
    key = (r["mode"], r["variant"], int(r["n"]), int(r["block"]) if r["variant"] == "blocked" else 0, int(r["threads_actual"]))
    loc[key].append(float(r["compute_ms"]))
L = {k: st.median(v) for k, v in loc.items()}
NUM["locality"] = {"|".join(map(str, k)): v for k, v in L.items()}
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1))
ax = axs[0]; N3 = [256, 512, 1024]
for i, (lab, var, blk) in enumerate((("ijk (baseline)", "ijk", 0), ("ikj (interchanged)", "ikj", 0), ("blocked, b = 64", "blocked", 64))):
    ax.plot(N3, [L[("serial", var, n, blk, 1)] for n in N3], marker="o", color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N3); ax.set_xticklabels(N3)
ax.set_title("One thread: loop order"); ax.set_xlabel("N"); ax.set_ylabel("Median time (ms, log)"); ax.legend()
ax = axs[1]; T = [1, 2, 4, 6]
ax.plot(T, T, color=INK2, lw=0.9, ls="--", label="ideal")
for i, (lab, var, blk) in enumerate((("ijk", "ijk", 0), ("ikj", "ikj", 0), ("blocked, b = 64", "blocked", 64))):
    base = L[("serial", var, 1024, blk, 1)]
    ax.plot(T, [base / L[("omp", var, 1024, blk, t)] for t in T], marker="o", color=C[i], label=lab)
ax.set_xticks(T); ax.set_title("OpenMP at N = 1024"); ax.set_xlabel("Threads (one per P-core)"); ax.set_ylabel("Speed-up over own serial (×)"); ax.legend()
save(fig, "fig03_cpu_locality.png")

cm = rows("evidence/cpu-locality/cache-model.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
ax = axs[0]
labs = [r["variant"] if r["variant"] != "blocked" else f"b={r['tile']}" for r in cm]
miss = [100 * (int(r["D1mr"]) + int(r["D1mw"])) / (int(r["Dr"]) + int(r["Dw"])) for r in cm]
NUM["cachegrind_miss_pct"] = dict(zip(labs, miss))
ax.bar(range(len(cm)), miss, 0.6, color=C[0])
for i, v in enumerate(miss): ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=7.5)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(labs); ax.set_ylim(0, 66)
ax.set_title("Modelled L1 data misses, N = 256"); ax.set_ylabel("Share of data references (%)")
ax = axs[1]
def probe(p):
    d = collections.defaultdict(list)
    for r in rows(p): d[int(r["working_set_kib"])].append(float(r["ns_per_load"]))
    return {k: st.median(v) for k, v in sorted(d.items())}
for i, (lab, p) in enumerate((("Core i7-12700H (laptop)", "evidence/cpu-locality/dependent-loads.csv"), ("EPYC 7B13 (Colab VM)", "evidence/tpu-colab/cache_latency_probe.csv"), ("Apple M5", "evidence/cpu-locality/dependent-loads-apple-m5.csv"))):
    d = probe(p); NUM[f"probe_{i}"] = d
    ax.plot(list(d), list(d.values()), marker="o", color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([16, 256, 4096, 65536]); ax.set_xticklabels(["16 KiB", "256 KiB", "4 MiB", "64 MiB"])
ax.set_title("Cost of one dependent load"); ax.set_ylabel("ns per load (log)"); ax.set_xlabel("Working-set size"); ax.legend()
save(fig, "fig04_cache.png")

# ---------------------------------------------------------------- tile sweep (RTX 3050 Ti)
ts = rows("evidence/gpu-tile-sweep/summary.csv")
fig, ax = plt.subplots(figsize=(5.2, 2.9)); w = 0.27
for j, t in enumerate((8, 16, 32)):
    y = [float(next(r for r in ts if int(r["n"]) == n and int(r["tile"]) == t and r["timing_scope"] == "gpu_kernel")["gflops"]) for n in N3]
    ax.bar([i + (j - 1) * w for i in range(3)], y, w - 0.03, color=C[j], label=f"{t} × {t} tile")
    for i, v in enumerate(y): ax.text(i + (j - 1) * w, v + 8, f"{v:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(3)); ax.set_xticklabels(N3); ax.set_xlabel("N"); ax.set_ylabel("Kernel throughput (GFLOP/s)"); ax.set_ylim(0, 700)
ax.legend(ncol=3, loc="upper left")
save(fig, "fig05_tile_sweep.png")

# ---------------------------------------------------------------- TPU (Colab)
tp = rows("evidence/tpu-colab/combined_cpu_tpu_summary.csv")
N5 = [256, 512, 1024, 2048, 4096]
def tget(variant, n, thr=None):
    c = [r for r in tp if r["variant"] == variant and int(r["n"]) == n and (thr is None or r["threads_or_cores"] == str(thr))]
    return c[0] if c else None
best_omp = {}
for n in N5:
    c = [r for r in tp if r["platform"] == "CPU" and int(r["n"]) == n and r["variant"].startswith("omp")]
    b = min(c, key=lambda r: float(r["median_ms"])); best_omp[n] = (float(b["median_ms"]), b["variant"], b["threads_or_cores"])
NUM["tpu_best_omp"] = best_omp
fig, ax = plt.subplots(figsize=(6.5, 3.7))
def line(lab, pts, i, **kw):
    xs = [n for n, v in pts if v is not None]; ys = [v for n, v in pts if v is not None]
    ax.plot(xs, ys, marker="o", color=C[i], label=lab, **kw)
line("CPU serial ijk", [(n, float(tget("serial-ijk", n)["median_ms"]) if tget("serial-ijk", n) else None) for n in N5], 0)
line("CPU serial ikj", [(n, float(tget("serial-ikj", n)["median_ms"])) for n in N5], 1)
line("CPU best OpenMP run", [(n, best_omp[n][0]) for n in N5], 2)
line("TPU incl. host copies (FP32)", [(n, float(tget("tpu-single-e2e-offload", n)["median_ms"])) for n in N5], 3)
line("TPU resident, FP32 highest", [(n, float(tget("tpu-single-resident-fp32", n)["median_ms"])) for n in N5], 6)
line("TPU resident, bfloat16", [(n, float(tget("tpu-single-resident-bf16", n)["median_ms"])) for n in N5], 7)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N5); ax.set_xticklabels(N5)
ax.set_xlabel("Matrix dimension N"); ax.set_ylabel("Median time per product (ms, log)"); ax.legend(ncol=2, loc="upper left"); ax.set_ylim(0.08, 3e6)
save(fig, "fig06_tpu_runtime.png")

fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
ax = axs[0]
for i, (lab, v) in enumerate((("With host copies", "tpu-single-e2e-offload"), ("Resident FP32 highest", "tpu-single-resident-fp32"), ("Resident bfloat16", "tpu-single-resident-bf16"))):
    ax.plot(N5, [float(tget(v, n)["gflops"]) / 1000 for n in N5], marker="o", color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N5); ax.set_xticklabels(N5)
ax.set_title("TPU throughput"); ax.set_ylabel("TFLOP/s (log)"); ax.set_xlabel("N"); ax.legend()
ax = axs[1]; N4 = [256, 512, 1024, 2048]
for i, (lab, v) in enumerate((("CPU FP32 (C++)", "serial-ikj"), ("TPU FP32 highest", "tpu-single-resident-fp32"), ("TPU default (MXU)", "tpu-single-resident-mxu"), ("TPU bfloat16", "tpu-single-resident-bf16"))):
    ax.plot(N4, [float(tget(v, n)["relative_frobenius_error"]) for n in N4], marker="o", color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N4); ax.set_xticklabels(N4); ax.set_ylim(1e-8, 1)
ax.set_title("Error against FP64 reference"); ax.set_ylabel("Relative Frobenius error (log)"); ax.set_xlabel("N"); ax.legend(loc="upper left", ncol=2, fontsize=7)
save(fig, "fig07_tpu_throughput_error.png")

# ---------------------------------------------------------------- IPL (Ryzen 9 7900X + RTX 5060 Ti)
ipl = rows("experiments/ipl_auction_matchups/results/benchmark_auction.csv")
names = ["L0 naive i-j-k", "L1 interchange i-k-j", "L2 tiled", "L3 OpenMP + SIMD (16 thr)", "L4 CUDA register-tiled", "L5 CUDA symmetric"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
ref = [float(r["refresh_ms"]) for r in ipl]; gem = [float(r["gemm_ms"]) for r in ipl]
NUM["ipl_refresh_ms"] = ref; NUM["ipl_gemm_ms"] = gem
cols = [C[0]] * 4 + [C[1]] * 2
ax.barh(range(6), ref, 0.6, color=cols)
for i, v in enumerate(ref): ax.text(v * 1.15, i, f"{fmt(v)} ms", va="center", fontsize=7.5)
for x, lab in ((1000, "1 s"), (100, "0.1 s")):
    ax.axvline(x, color=INK2, lw=0.9, ls="--"); ax.text(x * 1.1, -0.62, lab, ha="left", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(6)); ax.set_yticklabels(names, fontsize=7.5); ax.set_ylim(5.5, -0.95); ax.set_xscale("log"); ax.set_xlim(10, 6e5)
ax.set_title("Full lens refresh"); ax.set_xlabel("Median refresh time (ms, log)"); ax.grid(axis="y", visible=False)
ax = axs[1]
def gsplit(p):
    r = rows(p)[-1]; return [float(r["gpu_h2d_ms"]), float(r["gpu_kernel_ms"]), float(r["gpu_d2h_ms"])]
runs = [("L4\npageable", [float(ipl[4][k]) for k in ("gpu_h2d_ms", "gpu_kernel_ms", "gpu_d2h_ms")]),
        ("L4\npinned", gsplit("experiments/ipl_auction_matchups/results/pinned/L4/benchmark_auction.csv")),
        ("L5\npageable", [float(ipl[5][k]) for k in ("gpu_h2d_ms", "gpu_kernel_ms", "gpu_d2h_ms")]),
        ("L5\npinned", gsplit("experiments/ipl_auction_matchups/results/pinned/L5/benchmark_auction.csv"))]
NUM["ipl_gpu_split"] = {k.replace("\n", " "): v for k, v in runs}
bot = [0] * 4
for j, lab in enumerate(("Host → device", "Kernel", "Device → host")):
    y = [r[1][j] for r in runs]
    ax.bar(range(4), y, 0.6, bottom=bot, color=C[j], label=lab, edgecolor="white", linewidth=1.5)
    bot = [b + v for b, v in zip(bot, y)]
for i, v in enumerate(bot): ax.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in runs], fontsize=7.5); ax.set_ylim(0, 25)
ax.set_title("One GPU GEMM call"); ax.set_ylabel("CUDA-event time (ms)"); ax.legend(fontsize=7)
save(fig, "fig08_ipl_ladder.png")

fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
ax = axs[0]
tsc = rows("experiments/ipl_auction_matchups/results/study/thread_scaling.csv")
T = [int(r["threads"]) for r in tsc]; sp = [float(tsc[0]["gemm_ms"]) / float(r["gemm_ms"]) for r in tsc]
NUM["ipl_thread_speedup"] = dict(zip(T, sp))
ax.plot(T, T, color=INK2, lw=0.9, ls="--", label="ideal"); ax.plot(T, sp, marker="o", color=C[0], label="L3 GEMM")
for t, s in zip(T, sp): ax.text(t, s + 0.6, f"{s:.1f}×", ha="center", fontsize=7.5)
ax.axvline(12, color=GRID, lw=1); ax.text(12.2, 1, "12 physical cores", fontsize=7, color=INK2, rotation=90, va="bottom")
ax.set_xticks(T); ax.set_title("L3 thread scaling"); ax.set_xlabel("OpenMP threads"); ax.set_ylabel("Speed-up over 1 thread (×)"); ax.legend(loc="upper left")
ax = axs[1]
ls = sorted(rows("experiments/ipl_auction_matchups/results/lens_sweep.csv"), key=lambda r: float(r["gflop"]))
ax.barh(range(len(ls)), [float(r["refresh_ms"]) for r in ls], 0.6, color=C[1])
for i, r in enumerate(ls): ax.text(float(r["refresh_ms"]) + 2, i, f"{float(r['refresh_ms']):.0f} ms · {float(r['gflop']):.1f} GFLOP", va="center", fontsize=7)
ax.axvline(100, color=INK2, lw=0.9, ls="--"); ax.text(103, -0.62, "0.1 s", ha="left", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(len(ls))); ax.set_yticklabels([r["lens"] for r in ls], fontsize=7); ax.set_xlim(0, 240); ax.set_ylim(len(ls) - 0.5, -0.95)
ax.set_title("Every lens with L5 (GPU)"); ax.set_xlabel("Refresh time (ms)"); ax.grid(axis="y", visible=False)
NUM["ipl_lens"] = {r["lens"]: float(r["refresh_ms"]) for r in ls}
save(fig, "fig09_ipl_scaling_lenses.png")

# ---------------------------------------------------------------- ICP (Ryzen 9 7900X + RTX 5060 Ti)
kb = rows("experiments/pointcloud_icp/results/knn_benchmark.csv")
kn = ["L0 naive", "L1 GEMM rows (D stored)", "L2 fused tiled", "L3 fused + OpenMP (16 thr)", "L4 GPU, D materialised", "L5 GPU fused", "L6 GPU fused + register blocking"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]; ms = [float(r["ms"]) for r in kb]; NUM["knn_ms"] = ms
ax.barh(range(7), ms, 0.6, color=[C[0]] * 4 + [C[1]] * 3)
for i, v in enumerate(ms): ax.text(v * 1.15, i, f"{fmt(v)} ms", va="center", fontsize=7.5)
ax.set_yticks(range(7)); ax.set_yticklabels(kn, fontsize=7.5); ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlim(5, 2e5)
ax.set_title("One search, dragon scene"); ax.set_xlabel("Median time (ms, log)"); ax.grid(axis="y", visible=False)
ax = axs[1]
ks = rows("experiments/pointcloud_icp/results/knn_scaling.csv")
for i, (lv, lab) in enumerate(((2, "L2 1 core"), (3, "L3 16 threads"), (4, "L4 GPU stored D"), (5, "L5 GPU fused"), (6, "L6 GPU fused+reg"))):
    pts = [(int(r["n"]), float(r["ms"])) for r in ks if int(r["level"]) == lv]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=3.5, color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([4096, 16384, 65536, 262144, 1048576]); ax.set_xticklabels(["4k", "16k", "65k", "262k", "1M"])
ax.set_title("Scaling, N = M"); ax.set_xlabel("Points per cloud"); ax.set_ylabel("ms (log)"); ax.legend(fontsize=6.5, loc="upper left")
save(fig, "fig10_icp_knn.png")

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
ax = axs[0]
tr = [r for r in rows("experiments/pointcloud_icp/results/icp_dragon/icp_trace.csv") if r["kernel"] == "L6_cuda_fused_reg"]
ax.plot([int(r["iteration"]) for r in tr], [float(r["rot_err_deg"]) for r in tr], color=C[0])
ax.set_yscale("log"); ax.set_title("Dragon: rotation error (L6)"); ax.set_xlabel("ICP iteration"); ax.set_ylabel("Error vs known motion (degrees, log)")
ax = axs[1]; w = 0.2
sm = {s: rows(f"experiments/pointcloud_icp/results/icp_{s}/icp_summary.csv") for s in ("dragon", "redwood")}
NUM["icp_total_ms"] = {s: [float(r["total_ms"]) for r in v] for s, v in sm.items()}
for j, lab in enumerate(("L3 CPU 16 thr", "L4 GPU stored D", "L5 GPU fused", "L6 GPU fused+reg")):
    y = [float(sm[s][j]["total_ms"]) / 1000 for s in ("dragon", "redwood")]
    ax.bar([i + (j - 1.5) * w for i in range(2)], y, w - 0.02, color=C[j], label=lab)
    for i, v in enumerate(y): ax.text(i + (j - 1.5) * w, v * 1.12, f"{v:.1f}" if v >= 1 else f"{v:.2f}", ha="center", fontsize=7)
ax.axhline(1, color=INK2, lw=0.9, ls="--"); ax.set_yscale("log"); ax.set_ylim(0.3, 2500)
ax.set_xticks(range(2)); ax.set_xticklabels(["Dragon", "Redwood room"], fontsize=8)
ax.set_title("Full ICP alignment"); ax.set_ylabel("Total time (s, log)"); ax.legend(fontsize=7, ncol=2, loc="upper left")
save(fig, "fig11_icp_run.png")

# ---------------------------------------------------------------- cross-platform throughput
def gf(n, ms): return 2 * n ** 3 / (ms * 1e-3) / 1e9
m5 = collections.defaultdict(list)
for r in rows("evidence/cpu-locality/apple-silicon-m5-20261125/benchmark.csv"):
    m5[(r["mode"], r["variant"], int(r["n"]), int(r["block"]) if r["variant"] == "blocked" else 0, int(r["threads_actual"]))].append(float(r["compute_ms"]))
M5 = {k: st.median(v) for k, v in m5.items()}
NUM["m5"] = {"|".join(map(str, k)): v for k, v in M5.items()}
M5_BAR = [("Apple M5 · OpenMP ikj, 8 threads, N=1024", gf(1024, M5[("omp", "ikj", 1024, 0, 8)]), 0)]
_cbp = ROOT / "evidence/workstation-gpu-extras-20261204/cublas_baseline.csv"
CB_BAR = [("RTX 5060 Ti · cuBLAS SGEMM (library), N=4096", gf(4096, st.median(float(r["ms"]) for r in rows("evidence/workstation-gpu-extras-20261204/cublas_baseline.csv") if r["n"] == "4096" and r["scope"] == "resident")), 1)] if _cbp.exists() else []
_obp = ROOT / "evidence/workstation-cpu-extras-20261204/numpy_blas.csv"
OB_BAR = [("Ryzen 9 7900X · OpenBLAS (library), 16 threads, N=4096", gf(4096, st.median(float(r["ms"]) for r in rows("evidence/workstation-cpu-extras-20261204/numpy_blas.csv") if r["n"] == "4096" and r["blas_threads"] == "16")), 0)] if _obp.exists() else []
WS = resolve("results/ws-core/plots/summary.csv")   # core study repeated on the workstation (results/ is git-ignored)
ws = rows("results/ws-core/plots/summary.csv") if WS.exists() else []
def wget(variant, n, scope, thr=None):
    return next(r for r in ws if r["variant"] == variant and int(r["n"]) == n and r["timing_scope"] == scope and (thr is None or r["threads_actual"] == str(thr)))
WS_BAR = [("RTX 5060 Ti · tiled CUDA 16×16, N=2048", float(wget("cuda-tiled", 2048, "gpu_kernel")["gflops"]), 1)] if ws else []
items = [
    ("Xeon 2.0 GHz (Kaggle) · serial ijk, N=2048", float(cget("serial", 2048, "cpu_compute")["gflops"]), 0),
    ("Core i7-12700H · serial ikj, N=1024", gf(1024, L[("serial", "ikj", 1024, 0, 1)]), 0),
    ("Core i7-12700H · OpenMP ikj, 6 threads, N=1024", gf(1024, L[("omp", "ikj", 1024, 0, 6)]), 0),
    *M5_BAR,
    ("EPYC 7B13 (Colab) · OpenMP blocked 64, 8 threads, N=1024", float(tget("omp-blocked-b64", 1024, 8)["gflops"]), 0),
    ("Ryzen 9 7900X · OpenMP + SIMD tiled, 16 threads (IPL)", float(ipl[3]["gflops"]), 0),
    *OB_BAR,
    ("Tesla T4 · basic CUDA kernel, N=2048", float(cget("cuda-basic", 2048, "gpu_kernel")["gflops"]), 1),
    ("RTX 3050 Ti · tiled CUDA 16×16, N=1024", float(next(r for r in ts if r["n"] == "1024" and r["tile"] == "16" and r["timing_scope"] == "gpu_kernel")["gflops"]), 1),
    ("Tesla T4 · tiled CUDA 16×16, N=2048", float(cget("cuda-tiled", 2048, "gpu_kernel")["gflops"]), 1),
    *WS_BAR,
    ("RTX 5060 Ti · register-tiled CUDA kernel (IPL L4)", float(ipl[4]["kernel_gflops"]), 1),
    *CB_BAR,
    ("TPU v5 lite · FP32 highest, N=4096", float(tget("tpu-single-resident-fp32", 4096)["gflops"]), 2),
    ("TPU v5 lite · bfloat16, N=4096", float(tget("tpu-single-resident-bf16", 4096)["gflops"]), 2),
]
NUM["throughput"] = {k: v for k, v, _ in items}
fig, ax = plt.subplots(figsize=(6.8, 5.1))
ax.barh(range(len(items)), [v for _, v, _ in items], 0.62, color=[C[k] for _, _, k in items])
for i, (_, v, _) in enumerate(items): ax.text(v * 1.15, i, fmt(v), va="center", fontsize=7.5)
ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _, _ in items], fontsize=7.5); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(0.1, 2e6); ax.set_xlabel("Compute-only throughput (GFLOP/s, log)"); ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C[0], label="CPU"), Patch(color=C[1], label="GPU"), Patch(color=C[2], label="TPU")], loc="upper right", ncol=3)
save(fig, "fig12_throughput_overview.png")

(OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
print("wrote", len(list(OUT.glob("*.png"))), "figures to", OUT)

# ================================================================ additional findings figures
import math
# ---- roofline: workstation CPU (IPL L3) and GPU (ICP kernels)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
ax = axs[0]
pk = {(r["metric"], int(r["threads"])): float(r["value"]) for r in rows("experiments/ipl_auction_matchups/results/study/machine_peaks.csv")}
ai = [10 ** (i / 20) for i in range(-10, 61)]
for i, t in enumerate((16, 1)):
    ax.plot(ai, [min(pk[("fma_peak", t)], a * pk[("stream_triad", t)]) for a in ai], color=[INK, INK2][i], lw=1.6 if i == 0 else 1.1, ls="-" if i == 0 else "--", label=f"roof, {t} thread{'s' if t > 1 else ''}")
rp = rows("experiments/ipl_auction_matchups/results/study/roofline_points.csv")
xs = [float(r["gflop"]) * 1e9 / float(r["bytes_tile_model"]) for r in rp]; ys = [float(r["gflops"]) for r in rp]
ax.scatter(xs, ys, s=28, color=C[0], zorder=3, edgecolor="white", linewidth=1, label="L3, one point per lens")
NUM["roof_cpu"] = {"ai": xs, "gflops": ys, "ridge16": pk[("fma_peak", 16)] / pk[("stream_triad", 16)]}
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.3, 1000); ax.set_ylim(5, 4000)
ax.set_title("CPU: Ryzen 9 7900X, IPL product"); ax.set_xlabel("Arithmetic intensity, tile model (FLOP/byte)"); ax.set_ylabel("GFLOP/s (log)"); ax.legend(loc="lower right", fontsize=7)
ax = axs[1]
PEAK, BW = 23700.0, 448.0   # published RTX 5060 Ti FP32 peak and memory bandwidth, as used in the ICP notebook
ai = [10 ** (i / 20) for i in range(-10, 71)]
ax.plot(ai, [min(PEAK, a * BW) for a in ai], color=INK, lw=1.6, label="roof from published specs")
gp = []
for j, (lv, lab) in enumerate(((4, "L4 stored D"), (5, "L5 fused"), (6, "L6 fused + reg"))):
    r = kb[lv]; x = float(r["gflop"]) * 1e9 / float(r["dram_model_bytes"]); y = float(r["gflop"]) / (float(r["kernel_ms"]) * 1e-3)
    gp.append((lab, x, y)); ax.scatter([x], [y], s=34, color=C[j], zorder=3, edgecolor="white", linewidth=1)
    ax.annotate(f"{lab}\n{y:,.0f}", (x, y), textcoords="offset points", xytext=[(6, -16), (-8, -20), (6, 4)][j], ha=["left", "right", "left"][j], fontsize=7)
NUM["roof_gpu"] = gp
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.3, 3000); ax.set_ylim(100, 60000)
ax.set_title("GPU: RTX 5060 Ti, ICP search"); ax.set_xlabel("Arithmetic intensity, modelled (FLOP/byte)"); ax.legend(loc="upper left", fontsize=7)
roof_fig, roof_ax, roof_model = fig, ax, list(gp)   # the GPU panel is redrawn from Nsight Compute counters at the end of the script when they exist
save(fig, "fig13_roofline.png")

# ---- IPL: where a refresh goes, and tile-shape sensitivity
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]
stages = [("Aggregate + smooth", lambda r: float(r["aggregate_ms"]) + float(r["smooth_ms"])), ("Fingerprints", lambda r: float(r["features_ms"])),
          ("Transpose", lambda r: float(r["transpose_ms"])), ("GEMM", lambda r: float(r["gemm_ms"])), ("Top-k", lambda r: float(r["topk_ms"]))]
sel = [ipl[3], ipl[4], ipl[5]]; left = [0, 0, 0]; NUM["ipl_stage_ms"] = {}
for j, (lab, f) in enumerate(stages):
    v = [f(r) for r in sel]; NUM["ipl_stage_ms"][lab] = v
    ax.barh(range(3), v, 0.55, left=left, color=C[j], label=lab, edgecolor="white", linewidth=1.5)
    left = [a + b for a, b in zip(left, v)]
for i, t in enumerate(left): ax.text(t + 3, i, f"{t:.0f} ms", va="center", fontsize=7.5)
ax.set_yticks(range(3)); ax.set_yticklabels(["L3 CPU 16 thr", "L4 GPU", "L5 GPU symmetric"], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 262)
ax.set_title("Stages of one refresh"); ax.set_xlabel("ms"); ax.legend(fontsize=6.5, ncol=1, loc="center right"); ax.grid(axis="y", visible=False)
ax = axs[1]
tsw = rows("experiments/ipl_auction_matchups/results/study/tile_sweep.csv")
l3 = [r for r in tsw if r["level"] == "3"]; bjs = sorted({int(r["bj"]) for r in l3})
for i, bj in enumerate(bjs):
    v = [float(r["gemm_ms"]) for r in l3 if int(r["bj"]) == bj]
    ax.scatter([i] * len(v), v, s=14, color=C[0], alpha=0.75, edgecolor="white", linewidth=0.5)
allv = [float(r["gemm_ms"]) for r in l3]; NUM["ipl_tile_l3"] = {"n": len(l3), "min": min(allv), "max": max(allv), "bjs": bjs}
ax.set_xticks(range(len(bjs))); ax.set_xticklabels(bjs); ax.set_ylim(100, 190)
ax.set_title(f"L3 GEMM over {len(l3)} tile shapes"); ax.set_xlabel("Tile length along the inner loop (BJ)"); ax.set_ylabel("GEMM time (ms)")
save(fig, "fig14_ipl_stages_tiles.png")
(OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))

# ================================================================ core study repeated on the workstation
if ws:
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axs[0]; T = [1, 2, 4, 8]
    ax.plot(T, T, color=INK2, lw=0.9, ls="--", label="ideal"); NUM["ws_omp_speedup"] = {}
    for i, n in enumerate(NS):
        base = float(wget("serial", n, "cpu_compute")["median_ms"])
        y = [base / float(wget("omp", n, "cpu_compute", t)["median_ms"]) for t in T]; NUM["ws_omp_speedup"][n] = y
        ax.plot(T, y, marker="o", color=C[i], label=f"N = {n}")
    ax.set_xticks(T); ax.set_title("OpenMP ijk, Ryzen 9 7900X"); ax.set_xlabel("Threads"); ax.set_ylabel("Speed-up over serial (×)"); ax.legend(fontsize=7)
    ax = axs[1]; w = 0.38
    for j, (lab, get) in enumerate((("Tesla T4", cget), ("RTX 5060 Ti", wget))):
        y = [float(get("cuda-basic", n, "gpu_kernel")["median_ms"]) / float(get("cuda-tiled", n, "gpu_kernel")["median_ms"]) for n in NS]
        ax.bar([i + (j - 0.5) * w for i in range(4)], y, w - 0.04, color=C[j], label=lab)
        for i, v in enumerate(y): ax.text(i + (j - 0.5) * w, v + 0.04, f"{v:.2f}", ha="center", fontsize=6.3)
        NUM[f"tiling_ratio_{lab}"] = y
    ax.axhline(1, color=INK2, lw=0.8, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(NS); ax.set_ylim(0, 2.9)
    ax.set_title("Tiled vs basic kernel"); ax.set_xlabel("N"); ax.set_ylabel("Basic time / tiled time (×)"); ax.legend(fontsize=7, loc="upper right")
    ax = axs[2]
    for j, (lab, v) in enumerate((("Basic", "cuda-basic"), ("Tiled", "cuda-tiled"))):
        y = [float(wget(v, n, "gpu_kernel")["gflops"]) for n in NS]
        ax.bar([i + (j - 0.5) * w for i in range(4)], y, w - 0.04, color=C[j], label=lab)
    ax.set_xticks(range(4)); ax.set_xticklabels(NS); ax.set_title("Kernel rate, RTX 5060 Ti"); ax.set_xlabel("N"); ax.set_ylabel("GFLOP/s"); ax.legend(fontsize=7, loc="upper left")
    save(fig, "fig17_ws_core.png")
    (OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))

# ================================================================ Apple M5 locality campaign
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.1))
ax = axs[0]
for i, (lab, var, blk) in enumerate((("ijk (baseline)", "ijk", 0), ("ikj (interchanged)", "ikj", 0), ("blocked, b = 128", "blocked", 128))):
    ax.plot(NS, [M5[("serial", var, n, blk, 1)] for n in NS], marker="o", color=C[i], label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels(NS)
ax.set_title("Apple M5, one thread"); ax.set_xlabel("N"); ax.set_ylabel("Median time (ms, log)"); ax.legend()
ax = axs[1]; T = [1, 2, 4, 8]
ax.plot(T, T, color=INK2, lw=0.9, ls="--", label="ideal")
for i, (lab, var, blk) in enumerate((("ijk", "ijk", 0), ("ikj", "ikj", 0), ("blocked, b = 128", "blocked", 128))):
    base = M5[("serial", var, 2048, blk, 1)]
    ax.plot(T, [base / M5[("omp", var, 2048, blk, t)] for t in T], marker="o", color=C[i], label=lab)
ax.set_xticks(T); ax.set_title("Apple M5, OpenMP at N = 2048"); ax.set_xlabel("Threads (4 performance + 6 efficiency cores)"); ax.set_ylabel("Speed-up over own serial (×)"); ax.legend()
save(fig, "fig18_m5_locality.png")
(OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))

# ================================================================ workstation GPU extras (4 Dec): counters, cuBLAS
GX = ROOT / "evidence/workstation-gpu-extras-20261204"
if GX.exists():
    N5g = [256, 512, 1024, 2048, 4096]
    def ncu(label, launch="0"):
        out = {}
        for r in rows(f"evidence/workstation-gpu-extras-20261204/{label}/details.csv"):
            if r["ID"] == launch and r["Metric Value"] not in ("", "n/a"):
                out.setdefault((r["Section Name"], r["Metric Name"]), r["Metric Value"])
        return out
    def nv(m, sec, name): return float(m[(sec, name)])
    MW, SOL, OCC = "Memory Workload Analysis", "GPU Speed Of Light Throughput", "Occupancy"
    cnt = {v: {n: ncu(f"ncu/{v}-n{n}-tile16") for n in N5g} for v in ("cuda-basic", "cuda-tiled")}
    NUM["ncu_sweep"] = {v: {n: {"l1": nv(m, MW, "L1/TEX Hit Rate"), "l2": nv(m, MW, "L2 Hit Rate"), "dram_pct": nv(m, SOL, "DRAM Throughput"),
                                "mem_gbs": nv(m, MW, "Memory Throughput") / 1e9, "ms": nv(m, SOL, "Duration") / 1e6,
                                "l2_bytes": float(m[("Command line profiler metrics", "lts__t_bytes.sum")]), "occ": nv(m, OCC, "Achieved Occupancy"),
                                "sm_pct": nv(m, SOL, "Compute (SM) Throughput")} for n, m in d.items()} for v, d in cnt.items()}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for ax, key, title, ylab, logy in ((axs[0], "l2", "L2 cache hit rate", "%", False), (axs[1], "dram_pct", "DRAM throughput", "% of peak", False),
                                       (axs[2], "mem_gbs", "Memory throughput", "GB/s (log)", True)):
        for i, (v, lab) in enumerate((("cuda-basic", "Basic"), ("cuda-tiled", "Tiled 16 × 16"))):
            ax.plot(N5g, [NUM["ncu_sweep"][v][n][key] for n in N5g], marker="o", color=C[i], label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(N5g); ax.set_xticklabels(N5g, fontsize=7); ax.set_title(title); ax.set_xlabel("N"); ax.set_ylabel(ylab)
        if logy: ax.set_yscale("log")
        else: ax.set_ylim(0, 105)
    axs[0].legend(loc="lower left")
    save(fig, "fig19_ncu_sweep.png")

    kt = {}
    for d in sorted((GX / "kernels").iterdir()):
        t = rows(f"evidence/workstation-gpu-extras-20261204/kernels/{d.name}/timings.csv")
        kt[d.name] = (st.median(float(x["kernel_ms"]) for x in t), st.median(float(x["operation_ms"]) for x in t))
    cb = collections.defaultdict(list)
    for r in rows("evidence/workstation-gpu-extras-20261204/cublas_baseline.csv"): cb[(int(r["n"]), r["scope"])].append(float(r["ms"]))
    CB = {k: st.median(v) for k, v in cb.items()}
    NUM["gx_kernels"] = kt; NUM["cublas"] = {f"{k[0]}|{k[1]}": v for k, v in CB.items()}
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
    ax = axs[0]
    ser = (("Basic CUDA", lambda n: kt[f"cuda-basic-n{n}-tile16"][0]), ("Tiled CUDA 16 × 16", lambda n: kt[f"cuda-tiled-n{n}-tile16"][0]), ("cuBLAS SGEMM", lambda n: CB[(n, "resident")]))
    for i, (lab, f) in enumerate(ser):
        ax.plot(N5g, [gf(n, f(n)) / 1000 for n in N5g], marker="o", color=C[i], label=lab)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N5g); ax.set_xticklabels(N5g)
    ax.set_title("Resident kernel rate"); ax.set_xlabel("N"); ax.set_ylabel("TFLOP/s (log)"); ax.legend()
    ax = axs[1]
    ser = (("Basic CUDA", lambda n: kt[f"cuda-basic-n{n}-tile16"][1]), ("Tiled CUDA 16 × 16", lambda n: kt[f"cuda-tiled-n{n}-tile16"][1]), ("cuBLAS SGEMM", lambda n: CB[(n, "with_copies")]))
    for i, (lab, f) in enumerate(ser):
        ax.plot(N5g, [f(n) for n in N5g], marker="o", color=C[i], label=lab)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(N5g); ax.set_xticklabels(N5g)
    ax.set_title("Complete operation with copies"); ax.set_xlabel("N"); ax.set_ylabel("Median time (ms, log)"); ax.legend()
    save(fig, "fig20_cublas.png")
    (OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))

# ================================================================ workstation CPU extras (4 Dec)
CX = ROOT / "evidence/workstation-cpu-extras-20261204"
if CX.exists():
    cx = {r["label"]: r for r in rows("evidence/workstation-cpu-extras-20261204/summary.csv")}
    cms = lambda lab: float(cx[lab]["median_ms"])
    TT = [2, 4, 8, 12, 16]
    blas = collections.defaultdict(list)
    for r in rows("evidence/workstation-cpu-extras-20261204/numpy_blas.csv"): blas[(int(r["blas_threads"]), int(r["n"]))].append(float(r["ms"]))
    BL = {k: st.median(v) for k, v in blas.items()}
    NUM["cx"] = {k: float(v["median_ms"]) for k, v in cx.items()}; NUM["openblas"] = {f"{k[0]}|{k[1]}": v for k, v in BL.items()}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.15, 1, 1.15]})
    ax = axs[0]
    ax.plot([1] + TT, [1] + TT, color=INK2, lw=0.9, ls="--", label="ideal")
    for i, (lab, var) in enumerate((("ijk", "ijk"), ("ikj", "ikj"), ("blocked 64", "blocked-b64"))):
        base = cms(f"ladder-serial-{var}-n2048-p1")
        ax.plot([1] + TT, [1] + [base / cms(f"ladder-omp-{var}-n2048-p{t}") for t in TT], marker="o", color=C[i], label=lab)
    base = cms("ladder-serial-ikj-n2048-p1")
    ax.plot(TT, [base / cms(f"pinned-omp-ikj-n2048-p{t}") for t in TT], marker="s", ms=4, ls=":", color=C[1], label="ikj, pinned")
    ax.set_xticks([1] + TT); ax.set_title("Strong scaling, N = 2048"); ax.set_xlabel("Threads"); ax.set_ylabel("Speed-up over own serial (×)"); ax.legend(fontsize=6.5)
    ax = axs[1]
    wk = sorted((int(r["threads_requested"]), int(r["n"]), float(r["median_ms"])) for r in cx.values() if r["group"] == "weak")
    eff = [100 * wk[0][2] / w[2] for w in wk]; NUM["weak"] = [(w[0], w[1], w[2], e) for w, e in zip(wk, eff)]
    ax.bar(range(len(wk)), eff, 0.6, color=C[0])
    for i, e in enumerate(eff): ax.text(i, e + 2, f"{e:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(range(len(wk))); ax.set_xticklabels([w[0] for w in wk]); ax.set_ylim(0, 115)
    for i, w in enumerate(wk): ax.text(i, 3, f"N = {w[1]}", rotation=90, ha="center", va="bottom", fontsize=6.5, color="white")
    ax.set_title("Weak scaling, ikj"); ax.set_xlabel("Threads"); ax.set_ylabel("Efficiency (%)")
    ax = axs[2]
    bars = [("Serial ijk", gf(2048, cms("ladder-serial-ijk-n2048-p1")), 0), ("Serial ikj", gf(2048, cms("ladder-serial-ikj-n2048-p1")), 0),
            ("OpenMP ikj, 12 thr", gf(2048, cms("ladder-omp-ikj-n2048-p12")), 0), ("OpenBLAS, 1 thr", gf(2048, BL[(1, 2048)]), 1),
            ("OpenBLAS, 16 thr", gf(2048, BL[(16, 2048)]), 1)]
    ax.barh(range(len(bars)), [b[1] for b in bars], 0.6, color=[C[b[2]] for b in bars])
    for i, b in enumerate(bars): ax.text(b[1] * 1.15, i, fmt(b[1]), va="center", fontsize=7.5)
    ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars], fontsize=7.5); ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlim(0.2, 5000)
    ax.set_title("Throughput at N = 2048"); ax.set_xlabel("GFLOP/s (log)"); ax.grid(axis="y", visible=False)
    save(fig, "fig21_ws_cpu.png")

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axs[0]
    for i, var in enumerate(("ijk", "ikj")):
        ax.plot(TT, [max(1, int(cx[f"ladder-omp-{var}-n2048-p{t}"]["involuntary_ctx_switches"])) for t in TT], marker="o", color=C[i], label=f"OpenMP {var}")
    ax.set_yscale("log"); ax.set_xticks(TT); ax.set_title("Involuntary context switches, N = 2048"); ax.set_xlabel("Threads"); ax.set_ylabel("Count per run (log)"); ax.legend()
    ax = axs[1]
    ut = [float(cx["ladder-serial-ijk-n2048-p1"]["monitor_mean_util_pct"])] + [float(cx[f"ladder-omp-ijk-n2048-p{t}"]["monitor_mean_util_pct"]) for t in TT]
    ax.plot([1] + TT, [100 * t / 16 for t in [1] + TT], color=INK2, lw=0.9, ls="--", label="threads / 16 CPUs")
    ax.plot([1] + TT, ut, marker="o", color=C[0], label="measured")
    ax.set_xticks([1] + TT); ax.set_ylim(0, 105); ax.set_title("Mean CPU utilisation, ijk at N = 2048"); ax.set_xlabel("Threads"); ax.set_ylabel("% of 16 logical CPUs"); ax.legend()
    save(fig, "fig22_ws_cpu_monitor.png")
    (OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))

# ================================================================ GPU power and utilisation log (4 Dec)
if GX.exists():
    mon = []
    with open(GX / "gpu_monitor.csv", newline="") as f:
        rd = csv.reader(f); next(rd)
        for r in rd:
            try:
                hh, mm, ss = r[0].strip().split(" ")[1].split(":")
                mon.append((int(hh) * 3600 + int(mm) * 60 + float(ss), float(r[1].split()[0]), float(r[3].split()[0]), float(r[4])))
            except (ValueError, IndexError):
                pass
    t0 = mon[0][0]
    fig, axs = plt.subplots(2, 1, figsize=(6.8, 3.6), sharex=True)
    axs[0].plot([m[0] - t0 for m in mon], [m[2] for m in mon], color=C[0], lw=1.4)
    axs[0].set_ylabel("Power draw (W)"); axs[0].set_title("RTX 5060 Ti during the kernel and cuBLAS runs")
    axs[1].plot([m[0] - t0 for m in mon], [m[1] for m in mon], color=C[1], lw=1.4)
    axs[1].set_ylabel("GPU utilisation (%)"); axs[1].set_xlabel("Seconds since the start of the run"); axs[1].set_ylim(0, 105)
    NUM["gpu_monitor"] = {"samples": len(mon), "max_w": max(m[2] for m in mon), "min_w": min(m[2] for m in mon), "max_util": max(m[1] for m in mon), "max_temp": max(m[3] for m in mon)}
    save(fig, "fig23_gpu_monitor.png")
    (OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))


# ================================================================ roofline, GPU panel from measured counters
if GX.exists():
    ax = roof_ax; ax.clear()
    ai = [10 ** (i / 20) for i in range(-14, 107)]
    ax.plot(ai, [min(PEAK, a * BW) for a in ai], color=INK, lw=1.6, label="roof, published specs")
    cub = float(NUM["cublas"]["4096|resident"]); cub_g = 2 * 4096 ** 3 / (cub * 1e-3) / 1e9
    ax.axhline(cub_g, color=INK2, lw=1.0, ls=":", label=f"cuBLAS, N = 4,096 ({cub_g / 1000:.1f} TFLOP/s)")
    bat = next(r for r in rows("experiments/ipl_auction_matchups/results/benchmark_auction.csv") if r["level"] == "4")
    ipl_flop = 2.0 * int(bat["bat_rows"]) ** 2 * int(bat["bat_K"])
    icp_flop = float(kb[5]["gflop"]) * 1e9
    def app(label):
        m = ncu(f"ncu-apps/{label}")
        grid = [int(x) for x in rows(f"evidence/workstation-gpu-extras-20261204/ncu-apps/{label}/details.csv")[0]["Grid Size"].strip("()").split(",")]
        return {"ms": nv(m, SOL, "Duration") / 1e6, "l2_bytes": float(m[("Command line profiler metrics", "lts__t_bytes.sum")]),
                "mem_gbs": nv(m, MW, "Memory Throughput") / 1e9, "grid": grid}
    sw = NUM["ncu_sweep"]
    pts = []   # (label, family colour, FLOP, counters, label offset, ha)
    for v, lab in (("cuda-basic", "basic"), ("cuda-tiled", "tiled")):
        pts.append((f"core {lab}, N = 2,048", C[0], 2.0 * 2048 ** 3, sw[v][2048]))
    pts.append(("IPL L4", C[1], ipl_flop, app("ipl-L4"))); pts.append(("IPL L5", C[1], ipl_flop / 2, app("ipl-L5")))
    d4 = app("icp-L4")
    pts.append(("ICP L4 distance kernel", C[2], 8.0 * d4["grid"][1] * int(kb[5]["targets"]), d4))
    pts.append(("ICP L5", C[2], icp_flop, app("icp-L5"))); pts.append(("ICP L6", C[2], icp_flop, app("icp-L6")))
    meas = []
    for lab, col, flop, c in pts:
        y = flop / (c["ms"] * 1e-3) / 1e9; x2 = flop / c["l2_bytes"]; xd = flop / (c["mem_gbs"] * 1e9 * c["ms"] * 1e-3)
        ax.plot([x2, xd], [y, y], color=col, lw=1.0, alpha=0.7, zorder=2)
        ax.scatter([x2], [y], s=34, color=col, zorder=3, edgecolor="white", linewidth=1)
        ax.scatter([xd], [y], s=26, facecolor="white", edgecolor=col, linewidth=1.3, zorder=3)
        meas.append({"kernel": lab, "gflops": y, "ai_l2": x2, "ai_dram": xd, "ms": c["ms"], "l2_gb": c["l2_bytes"] / 1e9, "dram_gb": c["mem_gbs"] * c["ms"] * 1e-3})
    NUM["roof_gpu_measured"] = meas; NUM["roof_gpu_model"] = roof_model; NUM["cublas_gflops_4096"] = cub_g
    M = {m["kernel"]: m for m in meas}
    for key, text in (("core basic, N = 2,048", "core basic"), ("core tiled, N = 2,048", "core tiled (N = 2,048)"), ("IPL L5", "IPL L4, L5"),
                      ("ICP L5", "ICP L5"), ("ICP L6", "ICP L6")):
        ax.annotate(text, (M[key]["ai_dram"], M[key]["gflops"]), textcoords="offset points", xytext=(7, -2.5), ha="left", fontsize=7)
    ax.annotate("ICP L4 distance kernel", (M["ICP L4 distance kernel"]["ai_dram"], M["ICP L4 distance kernel"]["gflops"]), textcoords="offset points", xytext=(4, -13), ha="left", fontsize=7)
    from matplotlib.lines import Line2D
    h, _ = ax.get_legend_handles_labels()
    h += [Line2D([], [], marker="o", ls="", color=INK2, markeredgecolor="white", markersize=6, label="FLOP per byte through L2"),
          Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, markersize=5, label="FLOP per DRAM byte")]
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.2, 2e5); ax.set_ylim(100, 90000)
    ax.set_title("GPU: RTX 5060 Ti, measured kernels"); ax.set_xlabel("Arithmetic intensity, measured (FLOP/byte)")
    ax.legend(handles=h, loc="upper left", fontsize=6.5, ncol=2, columnspacing=1.0, handlelength=1.6)
    roof_fig.set_size_inches(7.4, 3.5)
    save(roof_fig, "fig13_roofline.png")
    (OUT.parent / "derived_numbers.json").write_text(json.dumps(NUM, indent=1, default=str))
