#!/usr/bin/env python3
"""MovieLens 100K item-to-item recommendation on the project's four matrix-multiplication kernels.

"People who liked X also liked Y" (item-based collaborative filtering) is two dense FP32 matrix
products, each run through matmul_bench with --input file:

  GEMM 1  similarity  S = X * X^T   X = items x users, user-mean-centred ratings with each item
                                    row scaled to unit length (adjusted cosine similarity)
  GEMM 2  scoring     P = R * S     R = users x items, user-mean-centred training ratings

Both are zero-padded to a square N x N matrix; padding does not change the real block.
A size sweep on real data uses the N most-rated movies and the min(N, 943) most active users
for each N. The full pipeline (all 1,682 movies, all 943 users) runs at N = 2,048 and is
scored with precision@k on the official u1.base / u1.test split.

The dataset is downloaded at run time and never committed (GroupLens licence: research use,
no redistribution, cite F. M. Harper and J. A. Konstan, ACM TiiS 5(4):19, 2015).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
N_USERS, N_ITEMS = 943, 1682
EXPECTED_ROWS = {"u.data": 100_000, "u1.base": 80_000, "u1.test": 20_000}
FULL_N = 2048            # smallest sweep size that holds all 1,682 movies
DEMO_ITEM = 50           # MovieLens item 50 is "Star Wars (1977)"
DEMO_USER = 1


# ---------------------------------------------------------------- data
def ensure_dataset(data_dir: Path) -> Path:
    """Return the ml-100k folder, downloading and checking it if needed."""
    folder = data_dir / "ml-100k"
    if not (folder / "u.data").is_file():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATA_URL}", flush=True)
        with urllib.request.urlopen(DATA_URL, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extractall(data_dir)
    for name, rows in EXPECTED_ROWS.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Missing {path}; delete {folder} and rerun to download again")
        with path.open(encoding="latin-1") as stream:
            count = sum(1 for _ in stream)
        if count != rows:
            raise ValueError(f"{path} has {count} rows, expected {rows}; the download may be corrupt")
    return folder


def read_ratings(path: Path) -> np.ndarray:
    """(user, item, rating) as 0-based int64 rows from a tab-separated MovieLens file."""
    table = np.loadtxt(path, dtype=np.int64, usecols=(0, 1, 2))
    table[:, :2] -= 1
    return table


def read_titles(path: Path) -> list[str]:
    titles = [""] * N_ITEMS
    with path.open(encoding="latin-1") as stream:
        for line in stream:
            fields = line.rstrip("\n").split("|")
            titles[int(fields[0]) - 1] = fields[1]
    return titles


def rating_matrix(triples: np.ndarray, users: int = N_USERS, items: int = N_ITEMS) -> np.ndarray:
    matrix = np.zeros((users, items), dtype=np.float64)
    matrix[triples[:, 0], triples[:, 1]] = triples[:, 2]
    return matrix


def centre_users(ratings: np.ndarray) -> np.ndarray:
    """Subtract each user's mean over the movies they rated; unrated entries stay 0."""
    rated = ratings > 0
    counts = rated.sum(axis=1, keepdims=True)
    means = np.divide(ratings.sum(axis=1, keepdims=True), counts, out=np.zeros_like(counts, dtype=np.float64),
                      where=counts > 0)
    return np.where(rated, ratings - means, 0.0)


def item_vectors(centred: np.ndarray) -> np.ndarray:
    """Items x users matrix with unit-length rows (zero rows stay zero)."""
    x = centred.T.copy()
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def size_subset(ratings: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the n most-rated movies and the min(n, users) most active users."""
    rated = ratings > 0
    items = np.argsort(-rated.sum(axis=0), kind="stable")[:min(n, ratings.shape[1])]
    users = np.argsort(-rated.sum(axis=1), kind="stable")[:min(n, ratings.shape[0])]
    return np.sort(items), np.sort(users)


def pad(matrix: np.ndarray, n: int) -> np.ndarray:
    if matrix.shape[0] > n or matrix.shape[1] > n:
        raise ValueError(f"Matrix {matrix.shape} does not fit in N={n}")
    out = np.zeros((n, n), dtype=np.float32)
    out[:matrix.shape[0], :matrix.shape[1]] = matrix
    return out


def top_k(scores: np.ndarray, exclude: np.ndarray, k: int) -> np.ndarray:
    """Per-row indices of the k highest scores, skipping excluded entries; ties by lower index."""
    masked = np.where(exclude, -np.inf, scores)
    return np.argsort(-masked, axis=1, kind="stable")[:, :k]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean fraction of shared items between matching rows of two top-k lists."""
    k = a.shape[1]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a.tolist(), b.tolist())]))


def precision_at_k(recommended: np.ndarray, test: np.ndarray, k: int, threshold: int = 4) -> float:
    """Share of the k recommendations a user later rated >= threshold, over users with such a test rating."""
    liked: dict[int, set[int]] = {}
    for user, item, rating in test.tolist():
        if rating >= threshold:
            liked.setdefault(user, set()).add(item)
    hits = [len(set(recommended[user, :k].tolist()) & items) / k for user, items in liked.items()]
    return float(np.mean(hits)) if hits else 0.0


# ---------------------------------------------------------------- kernels
# Build folders used by the project's scripts, CUDA-capable ones first.
BUILD_DIRS = ("build-slurm-gpu", "build-cuda", "build-kaggle", "build-slurm-cpu", "build-cmake", "build")


def find_binary(requested: str | None) -> Path:
    if requested:
        candidates = [Path(requested)]
    else:
        candidates = [ROOT / folder / sub / name for folder in BUILD_DIRS for sub in ("", "Release")
                      for name in ("matmul_bench", "matmul_bench.exe")]
    for path in candidates:
        if path.is_file():
            usage = subprocess.run([str(path), "--help"], capture_output=True, text=True).stdout
            if "|file" not in usage:
                raise ValueError(f"{path} was built before --input file existed; rebuild it from this branch "
                                 f"(cmake --build {path.parent}) or pass --binary")
            return path.resolve()
    raise ValueError("matmul_bench not found in " + ", ".join(BUILD_DIRS) +
                     "; build the project first (see usecase/README.md) or pass --binary")


def cuda_available(binary: Path, scratch: Path) -> bool:
    probe = subprocess.run([str(binary), "--variant", "cuda-basic", "--n", "2", "--input", "manual", "--warmup", "0",
                            "--repeats", "1", "--output-dir", str(scratch / "cuda-probe")], capture_output=True, text=True)
    return probe.returncode == 0


def write_problem(directory: Path, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Write A/B FP32 inputs and the FP64 reference of exactly those FP32 values; return the reference."""
    directory.mkdir(parents=True, exist_ok=True)
    a.astype("<f4").tofile(directory / "A.f32")
    b.astype("<f4").tofile(directory / "B.f32")
    reference = a.astype(np.float64) @ b.astype(np.float64)
    reference.astype("<f8").tofile(directory / "reference.f64")
    return reference


def run_kernel(binary: Path, variant: str, threads: int, n: int, problem: Path, output: Path,
               warmup: int, repeats: int) -> dict:
    command = [str(binary), "--variant", variant, "--n", str(n), "--threads", str(threads if variant == "omp" else 1),
               "--input", "file", "--a", str(problem / "A.f32"), "--b", str(problem / "B.f32"),
               "--reference", str(problem / "reference.f64"), "--warmup", str(warmup), "--repeats", str(repeats),
               "--output-dir", str(output)]
    print(f"  {variant:<10} N={n:<5}", end="", flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode not in (0, 3):
        raise RuntimeError(f"matmul_bench failed ({result.returncode}): {result.stderr.strip()}")
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    with (output / "timings.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    def median(field: str) -> float | None:
        values = [float(r[field]) for r in rows if r.get(field)]
        return float(np.median(values)) if values else None
    record = {"variant": variant, "n": n, "threads": int(rows[0]["threads_actual"]) if rows and rows[0]["threads_actual"] else 1,
              "validation_passed": summary["validation_passed"], "max_abs_error": summary["max_abs_error"],
              "cpu_ms": median("cpu_ms"), "kernel_ms": median("kernel_ms"), "operation_ms": median("operation_ms"),
              "trials": len(rows)}
    record["compute_ms"] = record["cpu_ms"] if variant in ("serial", "omp") else record["kernel_ms"]
    print(f" {record['compute_ms']:10.2f} ms  valid={summary['validation_passed']}", flush=True)
    c = np.fromfile(output / "C.f32", dtype="<f4").reshape(n, n)
    return {**record, "c": c}


# ---------------------------------------------------------------- pipeline
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", help="matmul_bench executable (default: first found in the project's build folders)")
    parser.add_argument("--data-dir", default=str(HERE / "data"), help="Where ml-100k/ lives or is downloaded")
    parser.add_argument("--output-dir", help="Default: usecase/results/<UTC timestamp>")
    parser.add_argument("--variants", default="auto", help="Comma list, or auto = serial,omp (+ CUDA if built)")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1), help="OpenMP threads")
    parser.add_argument("--sizes", default="256,512,1024,2048", help="Similarity size sweep on real data")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--keep-matrices", action="store_true",
                        help="Keep A/B/C/reference binaries (about 200 MB); by default only CSV/JSON/logs remain")
    args = parser.parse_args()
    try:
        binary = find_binary(args.binary)
        sizes = sorted({int(value) for value in args.sizes.split(",")})
        output = Path(args.output_dir) if args.output_dir else HERE / "results" / dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        if args.variants == "auto":
            variants = ["serial", "omp"] + (["cuda-basic", "cuda-tiled"] if cuda_available(binary, output) else [])
        else:
            variants = args.variants.split(",")
        folder = ensure_dataset(Path(args.data_dir).resolve())
        train, test = read_ratings(folder / "u1.base"), read_ratings(folder / "u1.test")
        titles = read_titles(folder / "u.item")
        ratings = rating_matrix(train)
        centred = centre_users(ratings)
        print(f"MovieLens 100K: {int((ratings > 0).sum())} training ratings, {len(test)} test ratings; "
              f"variants {', '.join(variants)}; OpenMP threads {args.threads}", flush=True)

        records, similarity = [], {}
        # Stage 1: item-item similarity on real data at each N, plus the full catalogue at N = 2,048.
        for n in sorted(set(sizes) | {FULL_N}):
            items, users = size_subset(ratings, n)
            x = item_vectors(centred[np.ix_(users, items)])          # items x users
            problem = output / f"similarity-n{n}" / "inputs"
            reference = write_problem(problem, pad(x, n), pad(x.T, n))
            useful = 2.0 * len(items) * len(users) * len(items)
            ref_top = top_k(reference[:len(items), :len(items)], np.eye(len(items), dtype=bool), args.k)
            print(f"Similarity N={n}: {len(items)} movies x {len(users)} users", flush=True)
            for variant in variants:
                run = run_kernel(binary, variant, args.threads, n, problem, output / f"similarity-n{n}" / variant,
                                 args.warmup, args.repeats)
                block = run.pop("c")[:len(items), :len(items)]
                run.update(stage="similarity", movies=len(items), users=len(users),
                           useful_gflops=useful / (run["compute_ms"] * 1e6),
                           neighbour_overlap=overlap(top_k(block, np.eye(len(items), dtype=bool), args.k), ref_top))
                records.append(run)
                if n == FULL_N:
                    similarity[variant] = block
            if n == FULL_N:
                full_reference = reference[:N_ITEMS, :N_ITEMS]

        # Stage 2: scores P = R * S for every user at N = 2,048, from the FP64 similarity rounded to FP32
        # so every variant multiplies identical inputs.
        problem = output / "scoring-n2048" / "inputs"
        reference = write_problem(problem, pad(centred, FULL_N), pad(full_reference, FULL_N))
        seen = ratings > 0
        ref_recs = top_k(reference[:N_USERS, :N_ITEMS], seen, args.k)
        popularity_recs = top_k(np.broadcast_to(seen.sum(axis=0).astype(float), seen.shape), seen, args.k)
        print("Scoring N=2048: 943 users x 1682 movies", flush=True)
        recommendations = {}
        for variant in variants:
            run = run_kernel(binary, variant, args.threads, FULL_N, problem, output / "scoring-n2048" / variant,
                             args.warmup, args.repeats)
            recs = top_k(run.pop("c")[:N_USERS, :N_ITEMS], seen, args.k)
            recommendations[variant] = recs
            run.update(stage="scoring", movies=N_ITEMS, users=N_USERS,
                       useful_gflops=2.0 * N_USERS * N_ITEMS * N_ITEMS / (run["compute_ms"] * 1e6),
                       recommendation_overlap=overlap(recs, ref_recs),
                       precision_at_k=precision_at_k(recs, test, args.k))
            records.append(run)

        quality = {"k": args.k, "precision_at_k_reference_fp64": precision_at_k(ref_recs, test, args.k),
                   "precision_at_k_popularity_baseline": precision_at_k(popularity_recs, test, args.k)}
        demo_variant = variants[-1]
        neighbours = top_k(similarity[demo_variant][DEMO_ITEM - 1:DEMO_ITEM], np.eye(N_ITEMS, dtype=bool)[DEMO_ITEM - 1:DEMO_ITEM], args.k)[0]
        examples = {"computed_with": demo_variant,
                    "similar_to": {"movie": titles[DEMO_ITEM - 1], "neighbours": [titles[i] for i in neighbours]},
                    "recommended_for_user": {"user": DEMO_USER, "movies": [titles[i] for i in recommendations[demo_variant][DEMO_USER - 1]]}}
        write_outputs(output, records, quality, examples, args, binary, variants)
        if not args.keep_matrices:
            for path in [*output.rglob("*.f32"), *output.rglob("*.f64")]:
                path.unlink()
        failed = [r for r in records if not r["validation_passed"]]
        print(f"\nPrecision@{args.k}: FP64 reference {quality['precision_at_k_reference_fp64']:.3f}, "
              f"popularity baseline {quality['precision_at_k_popularity_baseline']:.3f}")
        print(f"Movies like {examples['similar_to']['movie']}: {', '.join(examples['similar_to']['neighbours'][:5])}, ...")
        print(f"Results: {output}")
        return 3 if failed else 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Use case failed: {exc}", file=sys.stderr)
        return 1


def write_outputs(output: Path, records: list[dict], quality: dict, examples: dict, args, binary: Path,
                  variants: list[str]) -> None:
    fields = ["stage", "n", "movies", "users", "variant", "threads", "trials", "validation_passed", "max_abs_error",
              "cpu_ms", "kernel_ms", "operation_ms", "compute_ms", "useful_gflops", "speedup_vs_serial",
              "neighbour_overlap", "recommendation_overlap", "precision_at_k"]
    serial = {(r["stage"], r["n"]): r["compute_ms"] for r in records if r["variant"] == "serial"}
    for record in records:
        base = serial.get((record["stage"], record["n"]))
        record["speedup_vs_serial"] = base / record["compute_ms"] if base else None
    with (output / "usecase_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    summary = {"dataset": "MovieLens 100K (GroupLens), split u1.base/u1.test", "binary": str(binary),
               "variants": variants, "openmp_threads": args.threads, "warmup": args.warmup, "repeats": args.repeats,
               "timing": "compute_ms = cpu_ms for CPU variants, resident kernel_ms for CUDA; operation_ms adds H2D/D2H",
               "useful_gflops": "2*movies*users*movies (similarity) or 2*users*movies*movies (scoring) over compute_ms; "
                                "excludes zero padding",
               "quality": quality, "examples": examples, "results": records}
    (output / "usecase_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    try:
        os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib-cache"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sweep = [r for r in records if r["stage"] == "similarity"]
        sizes = sorted({r["n"] for r in sweep})
        fig, ax = plt.subplots(figsize=(8, 4.8))
        width = 0.8 / max(1, len(variants))
        for i, variant in enumerate(variants):
            times = [next((r["compute_ms"] for r in sweep if r["n"] == n and r["variant"] == variant), np.nan) for n in sizes]
            ax.bar(np.arange(len(sizes)) + i * width, times, width, label=variant)
        ax.set_xticks(np.arange(len(sizes)) + width * (len(variants) - 1) / 2, [str(n) for n in sizes])
        ax.set_yscale("log")
        ax.set(xlabel="N (top-N movies x top-N users, zero-padded)", ylabel="Median compute time (ms)",
               title="MovieLens item-item similarity recompute")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "usecase_similarity_time.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed; skipped plot", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
