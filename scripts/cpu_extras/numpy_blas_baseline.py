#!/usr/bin/env python3
"""Library baseline: FP32 matrix product through NumPy's BLAS. Usage: numpy_blas_baseline.py <threads> <repeats> <n ...>
Thread count is taken from the environment (OPENBLAS_NUM_THREADS etc.); <threads> is only echoed into the CSV.
Each result is validated against an FP64 product of the same inputs. Prints CSV rows without a header."""
import sys, time
import numpy as np

threads, repeats, sizes = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
for n in sizes:
    rng = np.random.default_rng(42)
    a = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, (n, n)).astype(np.float32)
    c = a @ b                                    # warm-up
    ref = a.astype(np.float64) @ b.astype(np.float64)
    err = float(np.linalg.norm(c - ref) / np.linalg.norm(ref))
    for trial in range(1, repeats + 1):
        t0 = time.perf_counter()
        c = a @ b
        ms = (time.perf_counter() - t0) * 1e3
        print(f"{threads},{n},{trial},{ms:.6f},{2 * n ** 3 / (ms * 1e6):.3f},{err:.3e}", flush=True)
