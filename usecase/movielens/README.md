# Use case: movie recommendations from MovieLens 100K

The benchmark multiplies seeded random matrices. This folder shows the same four kernels doing a real
job on a public dataset: **item-to-item collaborative filtering**, the "people who liked X also liked Y"
method behind classic recommender systems. Its expensive step is a dense matrix product, so it maps
onto `C = A x B` without changing any kernel.

## Dataset

[MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) from GroupLens: 100,000 ratings (1-5)
by 943 users of 1,682 movies, with fixed train/test splits (`u1.base` 80,000 / `u1.test` 20,000).

The licence allows research use but not redistribution, so the script downloads the archive into
`usecase/data/movielens/` (gitignored) and checks the row counts. Cite: F. M. Harper and J. A. Konstan,
"The MovieLens Datasets: History and Context", *ACM TiiS* 5(4):19, 2015.

## How the problem maps onto the kernels

| Step | Product | Shape of the real block | Padded to | Meaning |
|---|---|---|---|---|
| 1. Similarity | `S = X * X^T` | (1,682 x 943) * (943 x 1,682) | N = 2,048 | `X` holds each movie's ratings, mean-centred per user and scaled to unit length, so `S[i, j]` is the adjusted-cosine similarity of movies *i* and *j* |
| 2. Scoring | `P = R * S` | (943 x 1,682) * (1,682 x 1,682) | N = 2,048 | `R` is the mean-centred training ratings; `P[u, j]` scores unseen movie *j* for user *u*; the top 10 unseen movies are the recommendations |

Zero padding leaves the real block unchanged (tested), so every variant must reproduce the FP64
reference within the project's tolerance `|error| <= 1e-3 + 1e-3 |reference|`.

**Size sweep on real data.** For N = 256, 512, 1,024 and 2,048, step 1 uses the N most-rated movies and
the min(N, 943) most active users. This keeps the abstract's N range while every matrix comes from real
ratings.

**Same inputs for every variant.** Step 2 multiplies the FP64 similarity rounded to FP32, so all four
kernels score from identical inputs and any difference comes from the kernel alone.

## What is measured

| Question | Metric (in `usecase_results.csv` / `usecase_summary.json`) |
|---|---|
| Is each kernel correct on real data? | `validation_passed`, `max_abs_error` against the FP64 reference |
| Does it change any answer a user would see? | `neighbour_overlap` (top-10 similar movies) and `recommendation_overlap` (top-10 recommendations) against the FP64 reference |
| Is the output useful? | `precision_at_k`: share of recommended movies the user later rated 4 or 5 in `u1.test`, with a most-popular-movies baseline for context |
| How fast is a full refresh? | `compute_ms` (CPU time or resident GPU kernel time), `operation_ms` (GPU including transfers), `speedup_vs_serial` |
| How much of the work is real? | `useful_gflops` counts only the unpadded block. At N = 2,048 the real block (1,682 x 943 x 1,682) is about 31 % of the padded 2,048^3 work in both steps; report both GFLOPS figures |

The story for the report: recomputing every movie-to-movie similarity is an O(movies^2 x users) batch job.
The serial kernel takes tens of seconds; OpenMP divides that by the core count; the tiled GPU kernel brings it
to milliseconds, fast enough to refresh recommendations on demand rather than overnight.

## Run it

The script uses the first `matmul_bench` it finds in `build-slurm-gpu/`, `build-cuda/`, `build-kaggle/`,
`build-slurm-cpu/`, `build-cmake/` or `build/` (CUDA builds first). It needs a binary built from this branch,
because `--input file` is new; an older binary is reported with a rebuild hint. To build one from the repository root:

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON   # or =OFF for CPU only
cmake --build build-cuda -j
```

Then, with the project's Python environment active:

```bash
python3 usecase/movielens/movielens_similarity.py                       # auto: serial, omp, and CUDA if built
python3 usecase/movielens/movielens_similarity.py --repeats 1 --warmup 0   # quick check, a few minutes on a laptop
python3 usecase/movielens/movielens_similarity.py --binary build-cuda/matmul_bench --threads 8
```

Options: `--variants serial,omp,cuda-basic,cuda-tiled`, `--sizes 256,512,1024,2048`, `--k 10`,
`--data-dir` (if you downloaded the archive yourself), `--output-dir`, `--keep-matrices` (keeps the
~200 MB of input/output binaries; by default only CSV, JSON, logs and the plot remain).

With the default five timed runs, the serial N = 2,048 products dominate the runtime (each takes several
seconds to a minute depending on the CPU), so a full run takes roughly 5-15 minutes.

Outputs in `usecase/results/movielens/<timestamp>/`:

- `usecase_results.csv`: one row per stage, N and variant.
- `usecase_summary.json`: the same plus precision@10 for the FP64 reference and the popularity baseline,
  and two readable examples: the 10 movies most similar to *Star Wars (1977)* and the recommendations for user 1.
- `usecase_similarity_time.png`: similarity time per N and variant.

The kernels read the matrices through the new `matmul_bench --input file --a A.f32 --b B.f32` option
(little-endian FP32, row-major, N x N). Nothing else in the benchmark changed.

## Limitations to state in the report

- MovieLens ratings are about 6 % dense. Production recommenders use sparse kernels or approximate nearest
  neighbours; dense products are used here because they are the subject of the project, and the padding
  overhead is reported rather than hidden.
- The scores are the simple weighted sum `R * S`. On MovieLens 100K a most-popular baseline is strong, so
  precision@10 is reported for context; the claim is that all four kernels give the same recommendations,
  not that this recommender beats the state of the art.
- Kernel timings come from the same harness as the main benchmark (one warm-up, five timed runs, median),
  so they share its build settings (`--fmad=false`, no fast-math).

## Suggested ownership

Member C (validation and plots) owns the script and its results; member D runs it on the cluster/GPU machine
next to the main campaign and archives the output with `scripts/archive_results.py`.
