# Real-data use cases

The main benchmark multiplies seeded random matrices. These use cases run the same four kernels
(serial, OpenMP, basic CUDA, tiled CUDA) on public data, without changing any kernel. Every product
goes through `matmul_bench --input file --a A.f32 --b B.f32` and is validated against an FP64 reference,
with the same timing harness as the main campaign.

| Use case | Data | Matrix products | How N is set |
|---|---|---|---|
| [Movie recommendations](movielens/README.md) | MovieLens 100K (GroupLens) | Movie-movie similarity `S = X X^T`, then scores `P = R S` | Top-N movies x top-N users, zero-padded; all 1,682 movies at N = 2,048 |
| [Football Expected Threat](football/README.md) | StatsBomb Open Data, FIFA World Cup 2022 | Markov-chain series `I + M + ... + M^31` by doubling: 9 products | Pitch zones: 16x16, 32x16, 32x32, 64x32 = 256 to 2,048, no padding |

Shared code: [`kernels.py`](kernels.py) finds `matmul_bench`, writes the FP32 inputs and FP64 reference,
runs one variant and returns the product and its timings.

## Build once, then run either use case

`--input file` is new on this branch, so build `matmul_bench` from it (older binaries are rejected with
a rebuild hint):

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON   # or -DMATMUL_ENABLE_CUDA=OFF
cmake --build build-cuda -j && ctest --test-dir build-cuda --output-on-failure
python3 usecase/movielens/movielens_similarity.py --repeats 1 --warmup 0
python3 usecase/football/football_xt.py --max-matches 8 --repeats 1 --warmup 0
```

The scripts look for the binary in `build-slurm-gpu/`, `build-cuda/`, `build-kaggle/`, `build-slurm-cpu/`,
`build-cmake/` and `build/` (CUDA builds first), or take `--binary`. Variants default to serial and OpenMP,
plus both CUDA kernels when the binary has CUDA.

Downloaded data goes to `usecase/data/` and outputs to `usecase/results/`; both are gitignored because
neither dataset may be redistributed. Archive final outputs with `scripts/archive_results.py` if needed.
