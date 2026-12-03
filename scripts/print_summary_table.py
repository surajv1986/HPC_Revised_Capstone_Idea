import csv

with open("results/mac-locality-evidence/summary.csv", "r") as f:
    rows = list(csv.DictReader(f))

data = {}
for r in rows:
    key = (int(r["n"]), r["mode"], r["variant"], int(r["block"]), int(r["threads_actual"]))
    data[key] = {
        "median_ms": float(r["median_ms"]),
        "gflops": float(r["gflops"]),
        "q1_ms": float(r["q1_ms"]),
        "q3_ms": float(r["q3_ms"]),
        "iqr_ms": float(r["iqr_ms"]),
    }

sizes = [256, 512, 1024, 2048]

print("# Complete Summary of CPU Locality Benchmarks on Apple Silicon M5\n")
for n in sizes:
    base = data[(n, "serial", "ijk", 32, 1)]["median_ms"]
    print(f"### Matrix Size N = {n} (Baseline: {base:.2f} ms)")
    print("| Implementation | Mode | Threads | Block | Median (ms) | IQR (ms) | GFLOPS | Speedup vs Base | Efficiency |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    
    # 1. Serial ijk
    d = data[(n, "serial", "ijk", 32, 1)]
    print(f"| Naive `ijk` (Baseline) | Serial | 1 | - | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | 1.00x | 1.00 |")
    
    # 2. Serial ikj
    d = data[(n, "serial", "ikj", 32, 1)]
    sp = base / d['median_ms']
    print(f"| Loop Interchange `ikj` | Serial | 1 | - | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | **{sp:.2f}x** | - |")
    
    # 3. Serial blocked (all blocks)
    for b in [16, 32, 64, 128]:
        d = data[(n, "serial", "blocked", b, 1)]
        sp = base / d['median_ms']
        print(f"| Tiled / Blocked (B={b}) | Serial | 1 | {b} | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | {sp:.2f}x | - |")
        
    # 4. OpenMP ijk (thread scaling)
    for p in [1, 2, 4, 8]:
        d = data[(n, "omp", "ijk", 32, p)]
        sp = base / d['median_ms']
        eff = sp / p
        print(f"| Naive `ijk` + OpenMP | Multithreaded | {p} | - | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | {sp:.2f}x | {eff:.2f} |")

    # 5. OpenMP ikj (thread scaling)
    for p in [1, 2, 4, 8]:
        d = data[(n, "omp", "ikj", 32, p)]
        sp = base / d['median_ms']
        eff = sp / p
        print(f"| Loop Interchange `ikj` + OpenMP | Multithreaded | {p} | - | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | **{sp:.2f}x** | {eff:.2f} |")

    # 6. OpenMP blocked (best block per thread)
    for p in [1, 2, 4, 8]:
        best_b = min([16, 32, 64, 128], key=lambda b: data[(n, "omp", "blocked", b, p)]["median_ms"])
        d = data[(n, "omp", "blocked", best_b, p)]
        sp = base / d['median_ms']
        eff = sp / p
        print(f"| Tiled `blocked` + OpenMP (B={best_b}) | Multithreaded | {p} | {best_b} | {d['median_ms']:.2f} | {d['iqr_ms']:.3f} | {d['gflops']:.2f} | **{sp:.2f}x** | {eff:.2f} |")
        
    print("\n")
