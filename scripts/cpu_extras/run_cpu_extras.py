#!/usr/bin/env python3
"""CPU-side measurements the final report is still missing. Run inside WSL/Linux from the repository root:

    source .venv/bin/activate
    python scripts/cpu_extras/run_cpu_extras.py

It builds the CPU locality benchmark if needed (build-cpu-extras/), then runs, with a CPU monitor sampling in
the background, five groups of measurements and writes everything to results/ws-cpu-extras-<timestamp>/:

  ladder   serial ijk / ikj / blocked and OpenMP thread sweeps on this machine (default thread placement)
  pinned   the OpenMP sweeps again with OMP_PROC_BIND=close OMP_PLACES=cores
  weak     weak scaling of OpenMP ikj: N grows with the thread count so that N^3 per thread stays constant
  blas     NumPy/BLAS FP32 matmul at 1 thread and all threads (library baseline, validated against FP64)
  perf     perf stat hardware counters for ijk / ikj / blocked, if perf is installed and permitted

Outputs: summary.csv (one row per configuration: median, IQR, GFLOP/s, context switches, peak memory, busy cores),
cpu_monitor.csv (per-sample utilisation, frequency, temperature), numpy_blas.csv, perf/*.txt, status.txt.
Every step is independent; a failed or unavailable step is recorded in status.txt and the run continues.
"""
import argparse, csv, json, os, platform, shutil, statistics, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Monitor(threading.Thread):
    """Samples per-CPU utilisation (/proc/stat), clock (/proc/cpuinfo) and thermal zones every `interval` seconds."""

    def __init__(self, path, interval=0.5):
        super().__init__(daemon=True)
        self.path, self.interval, self.phase, self.stop_flag = path, interval, "idle", threading.Event()
        self.samples = []

    @staticmethod
    def read_stat():
        out = {}
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("cpu") and line[3].isdigit():
                    p = line.split()
                    v = list(map(int, p[1:9]))
                    out[int(p[0][3:])] = (sum(v), v[3] + v[4])   # total, idle + iowait
        return out

    @staticmethod
    def read_mhz():
        vals = []
        try:
            with open("/proc/cpuinfo") as f:
                vals = [float(l.split(":")[1]) for l in f if l.lower().startswith("cpu mhz")]
        except (OSError, ValueError):
            pass
        return vals

    @staticmethod
    def read_temp():
        vals = []
        for z in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                vals.append(int(z.read_text()) / 1000.0)
            except (OSError, ValueError):
                pass
        return max(vals) if vals else None

    def run(self):
        prev = self.read_stat()
        with open(self.path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["utc", "phase", "mean_util_pct", "busy_cpus_over_50pct", "max_cpu_util_pct", "mhz_mean", "mhz_max", "temp_max_c", "per_cpu_util_pct"])
            while not self.stop_flag.wait(self.interval):
                cur = self.read_stat()
                util = []
                for c in sorted(cur):
                    dt = cur[c][0] - prev.get(c, cur[c])[0]
                    di = cur[c][1] - prev.get(c, cur[c])[1]
                    util.append(0.0 if dt <= 0 else 100.0 * (1 - di / dt))
                prev = cur
                mhz = self.read_mhz()
                row = (self.phase, sum(util) / max(1, len(util)), sum(u > 50 for u in util), max(util) if util else 0.0)
                self.samples.append(row)
                w.writerow([utc(), row[0], f"{row[1]:.1f}", row[2], f"{row[3]:.1f}", f"{statistics.mean(mhz):.0f}" if mhz else "",
                            f"{max(mhz):.0f}" if mhz else "", self.read_temp() or "", " ".join(f"{u:.0f}" for u in util)])
                f.flush()

    def phase_stats(self, phase):
        rows = [s for s in self.samples if s[0] == phase]
        if not rows:
            return "", ""
        return f"{statistics.mean(r[1] for r in rows):.1f}", max(r[2] for r in rows)


def quantiles(v):
    v = sorted(v)
    if len(v) == 1:
        return v[0], v[0], v[0]
    q = statistics.quantiles(v, n=4, method="inclusive")
    return q[0], statistics.median(v), q[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", help="cpu_locality_bench to use; built into build-cpu-extras/ when omitted")
    ap.add_argument("--output-dir")
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--threads", type=int, nargs="+", help="default: 1 2 4 8 12 16 ... up to the CPUs available")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--weak-base", type=int, default=1024, help="N for one thread in the weak-scaling series")
    ap.add_argument("--blas-sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    ap.add_argument("--perf-n", type=int, default=1024)
    ap.add_argument("--skip", nargs="*", default=[], choices=["ladder", "pinned", "weak", "blas", "perf"])
    ap.add_argument("--keep-matrices", action="store_true", help="keep the A/B/C .f32 dumps of every run (large)")
    a = ap.parse_args()

    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    threads = a.threads or [t for t in (1, 2, 4, 8, 12, 16, 24, 32) if t <= ncpu]
    par = [t for t in threads if t > 1]
    out = Path(a.output_dir) if a.output_dir else ROOT / "results" / f"ws-cpu-extras-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.txt"

    def note(msg):
        line = f"{datetime.now(timezone.utc):%H:%M:%S} {msg}"
        print(line, flush=True)
        with open(status, "a") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ build
    binary = Path(a.binary) if a.binary else ROOT / "build-cpu-extras" / "cpu_locality_bench"
    if not binary.exists():
        note("building cpu_locality_bench into build-cpu-extras/")
        cfg = ["cmake", "-S", str(ROOT), "-B", str(ROOT / "build-cpu-extras"), "-DCMAKE_BUILD_TYPE=Release",
               "-DMATMUL_ENABLE_CUDA=OFF", "-DMATMUL_ENABLE_CPU_LOCALITY=ON"]
        with open(out / "build.log", "w") as log:
            ok = subprocess.run(cfg, stdout=log, stderr=subprocess.STDOUT).returncode == 0 and \
                 subprocess.run(["cmake", "--build", str(ROOT / "build-cpu-extras"), "--parallel", "--target", "cpu_locality_bench"],
                                stdout=log, stderr=subprocess.STDOUT).returncode == 0
        if not ok or not binary.exists():
            note(f"BUILD FAILED, see {out / 'build.log'}")
            return 2

    def cpu_model():
        try:
            with open("/proc/cpuinfo") as f:
                return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        except (OSError, StopIteration):
            return platform.processor()

    info = {"started_utc": utc(), "platform": platform.platform(), "cpu_model": cpu_model(), "cpus_available": ncpu, "threads": threads,
            "sizes": a.sizes, "repeats": a.repeats, "binary": str(binary), "python": sys.version.split()[0],
            "binary_version": subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout.strip(),
            "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "omp_env_at_start": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES")},
            "tools": {t: shutil.which(t) for t in ("perf", "mpstat", "cmake")}}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    mon = Monitor(out / "cpu_monitor.csv")
    mon.start()
    time.sleep(2.0)   # idle baseline
    summary = []

    def run(group, mode, variant, n, block, t, env_extra=None, repeats=None, label_suffix=""):
        label = f"{group}-{mode}-{variant}{'-b%d' % block if variant == 'blocked' else ''}-n{n}-p{t}{label_suffix}"
        d = out / "runs" / label            # created by the benchmark itself; it refuses an existing directory
        logs = out / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        for k in ("OMP_PROC_BIND", "OMP_PLACES"):
            env.pop(k, None)
        env.update(env_extra or {})
        cmd = [str(binary), "--mode", mode, "--variant", variant, "--n", str(n), "--block", str(block), "--threads", str(t),
               "--warmup", "1", "--repeats", str(repeats or a.repeats), "--seed", "42", "--output-dir", str(d)]
        mon.phase = label
        t0 = time.perf_counter()
        with open(logs / f"{label}.stdout.txt", "w") as so, open(logs / f"{label}.stderr.txt", "w") as se:
            p = subprocess.Popen(cmd, stdout=so, stderr=se, env=env)
            _, st, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(st) if hasattr(os, "waitstatus_to_exitcode") else st >> 8
        wall = time.perf_counter() - t0
        time.sleep(0.6)
        util, busy = mon.phase_stats(label)
        mon.phase = "idle"
        if not a.keep_matrices:
            for f in d.glob("*.f32"):
                try:
                    f.unlink()
                except OSError:
                    pass
        tf = d / "timings.csv"
        if p.returncode != 0 or not tf.exists():
            note(f"{label} FAILED (exit {p.returncode}), see {logs / (label + '.stderr.txt')}")
            return None
        rows = list(csv.DictReader(open(tf)))
        ms = [float(r["compute_ms"]) for r in rows]
        q1, med, q3 = quantiles(ms)
        rec = {"group": group, "label": label, "mode": mode, "variant": variant, "n": n, "block": block if variant == "blocked" else "",
               "threads_requested": t, "threads_actual": rows[0]["threads_actual"], "omp_proc_bind": (env_extra or {}).get("OMP_PROC_BIND", ""),
               "omp_places": (env_extra or {}).get("OMP_PLACES", ""), "trials": len(ms), "median_ms": f"{med:.6f}", "q1_ms": f"{q1:.6f}",
               "q3_ms": f"{q3:.6f}", "iqr_ms": f"{q3 - q1:.6f}", "gflops": f"{2 * n ** 3 / (med * 1e6):.3f}",
               "validation_passed": all(r["validation_passed"] == "true" for r in rows), "max_abs_error": rows[0]["max_abs_error"],
               "process_wall_s": f"{wall:.3f}", "process_user_s": f"{ru.ru_utime:.3f}", "process_sys_s": f"{ru.ru_stime:.3f}",
               "max_rss_mib": f"{ru.ru_maxrss / 1024:.1f}", "voluntary_ctx_switches": ru.ru_nvcsw, "involuntary_ctx_switches": ru.ru_nivcsw,
               "monitor_mean_util_pct": util, "monitor_peak_busy_cpus": busy}
        summary.append(rec)
        note(f"{label}: median {med:.3f} ms, {rec['gflops']} GFLOP/s, busy CPUs {busy}")
        return rec

    def write_summary():
        if summary:
            with open(out / "summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(summary[0]))
                w.writeheader()
                w.writerows(summary)

    try:
        # -------------------------------------------------------------- ladder
        if "ladder" not in a.skip:
            for n in a.sizes:
                run("ladder", "serial", "ijk", n, 32, 1)
                run("ladder", "serial", "ikj", n, 32, 1)
                for b in (64, 128):
                    run("ladder", "serial", "blocked", n, b, 1)
                for t in par:
                    run("ladder", "omp", "ikj", n, 32, t)
                    run("ladder", "omp", "blocked", n, 64, t)
                if n >= 1024:
                    for t in par:
                        run("ladder", "omp", "ijk", n, 32, t)
                write_summary()
        # -------------------------------------------------------------- pinned
        if "pinned" not in a.skip:
            pin = {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
            for n in [s for s in a.sizes if s >= 1024] or a.sizes[-1:]:
                for t in par:
                    run("pinned", "omp", "ikj", n, 32, t, pin)
                    run("pinned", "omp", "blocked", n, 64, t, pin)
                write_summary()
        # -------------------------------------------------------------- weak scaling
        if "weak" not in a.skip:
            for t in threads:
                n = int(round(a.weak_base * t ** (1 / 3)))
                run("weak", "omp", "ikj", n, 32, t)
            write_summary()
        # -------------------------------------------------------------- BLAS baseline
        if "blas" not in a.skip:
            ok = True
            with open(out / "numpy_blas.csv", "w") as f:
                f.write("blas_threads,n,trial,ms,gflops,relative_frobenius_error\n")
            for t in sorted({1, ncpu}):
                env = dict(os.environ, OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t), OMP_NUM_THREADS=str(t))
                mon.phase = f"blas-p{t}"
                r = subprocess.run([sys.executable, str(Path(__file__).with_name("numpy_blas_baseline.py")), str(t), str(a.repeats),
                                    *map(str, a.blas_sizes)], env=env, capture_output=True, text=True)
                mon.phase = "idle"
                with open(out / "numpy_blas.csv", "a") as f:
                    f.write(r.stdout)
                if r.returncode != 0:
                    ok = False
                    (out / "numpy_blas_stderr.txt").write_text(r.stderr)
            note("blas: NumPy baseline ok" if ok else "blas: NumPy baseline FAILED (see numpy_blas_stderr.txt; is numpy installed?)")
        # -------------------------------------------------------------- perf counters
        if "perf" not in a.skip:
            perf = shutil.which("perf")
            if not perf:
                note("perf: skipped, perf not installed (sudo apt install linux-tools-generic; hardware events may still be hidden under WSL2)")
            else:
                (out / "perf").mkdir()
                events = "cycles,instructions,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses"
                for variant, block, reps in (("ijk", 32, 3), ("ikj", 32, 30), ("blocked", 64, 30)):
                    d = out / "perf" / f"serial-{variant}-n{a.perf_n}"
                    cmd = [perf, "stat", "-x,", "-e", events, "-o", str(d) + ".txt", "--", str(binary), "--mode", "serial", "--variant", variant,
                           "--n", str(a.perf_n), "--block", str(block), "--threads", "1", "--warmup", "1", "--repeats", str(reps), "--seed", "42",
                           "--output-dir", str(d)]
                    mon.phase = f"perf-{variant}"
                    r = subprocess.run(cmd, capture_output=True, text=True)
                    mon.phase = "idle"
                    txt = Path(str(d) + ".txt").read_text() if Path(str(d) + ".txt").exists() else ""
                    supported = sum(1 for l in txt.splitlines() if l and not l.startswith("#") and "<not supported>" not in l and "<not counted>" not in l)
                    Path(str(d) + ".stderr.txt").write_text(r.stderr)
                    note(f"perf: serial {variant} N={a.perf_n}: exit {r.returncode}, {supported} of 8 events counted")
                    if not a.keep_matrices:
                        for f in d.glob("*.f32"):
                            try:
                                f.unlink()
                            except OSError:
                                pass
    finally:
        time.sleep(1.0)
        mon.stop_flag.set()
        mon.join(timeout=3)
        write_summary()
        info["finished_utc"] = utc()
        (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"\nDone. Results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
