# Use case: football Expected Threat (xT)

**Question:** how dangerous is it to have the ball in each part of the pitch, and which players move it
into dangerous areas most often? Expected Threat (xT, popularised by Karun Singh, 2018) answers it
with a Markov chain over pitch zones. Computing it means multiplying a zone-to-zone transition matrix
by itself repeatedly, which is exactly the project's dense FP32 `C = A x B`.

## Why it fits the abstract

- **N is the pitch grid.** 16x16 = 256, 32x16 = 512, 32x32 = 1,024 and 64x32 = 2,048 zones give the
  abstract's N range exactly, with no padding: every multiplied element is real.
- **Several products in a row.** One xT computation is a chain of 9 dense products (below), so it also
  shows how FP32 rounding accumulates against an FP64 chain.
- **A finer grid is the HPC trade-off.** Analysts want finer zones, but the work grows as N^3: going
  from 16x16 to 64x32 multiplies it by 512. That is where OpenMP and the tiled GPU kernel matter.

## Data

[StatsBomb Open Data](https://github.com/statsbomb/open-data): free event data with x/y locations for
every pass, carry and shot, plus StatsBomb's xG per shot. Default: FIFA World Cup 2022 (64 matches,
about 180 MB of JSON, cached in `usecase/data/statsbomb/`). `--competition "UEFA Euro" --season 2024`
or `2020`, or World Cup `2018`, also work. The data is downloaded at run time and never committed;
the report must credit StatsBomb as the data source, as their user agreement requires.

## The model

For a grid of N zones, from every completed pass or carry (moves), every incomplete pass, dispossession
or miscontrol (failed actions) and every non-penalty shot:

| Symbol | Meaning |
|---|---|
| `M[z, z']` | moves from z to z' divided by all actions in z, so each row sums to the chance the ball is moved on from z |
| `r[z]` | shots from z divided by all actions in z, times the mean StatsBomb xG of those shots |
| `xT = (I + M + M^2 + ... + M^(K-1)) r` | chance that having the ball in z leads to a goal within the next K actions |

The series uses doubling, so K = 2^steps actions needs `2 * steps - 1` products:

```
S = I, P = M
repeat steps times:   S = S + P S        (product "PS")
                      P = P P            (product "PP", skipped on the last step)
```

The default `--steps 5` gives a 32-action horizon (longer than almost all possessions) from 9 products per
grid. `xT added` for each player is the sum of `xT[end] - xT[start]` over their completed passes and carries.

## What is measured

| Question | Output field |
|---|---|
| Is every product correct? | `validation_passed`, `max_abs_error` per product (FP64 reference of that product's own inputs) |
| Does FP32 rounding over the chain change the answer? | `xt_max_abs_diff_vs_fp64_chain`, `top_zone_overlap` (top-10 zones vs a pure FP64 chain) |
| How fast is one xT computation? | `compute_ms` per product and summed per chain, `operation_ms` for GPU including transfers, `speedup_vs_serial` |
| Is the result sensible? | `xt_heatmaps.png` (threat should peak in front of goal) and the top players by xT added |

Each variant feeds its own FP32 results into the next product, unlike the MovieLens case, because the
accumulation of rounding error is part of what this use case shows.

## Run it

From the repository root, after building `matmul_bench` on this branch (see [../README.md](../README.md)):

```bash
python3 usecase/football/football_xt.py --max-matches 8 --repeats 1 --warmup 0   # quick check
python3 usecase/football/football_xt.py                                          # all 64 matches, 1 warm-up + 3 timed runs
```

Options: `--sizes 256,512,1024,2048`, `--steps 5`, `--variants serial,omp,cuda-basic,cuda-tiled`,
`--threads 8`, `--competition`, `--season`, `--max-matches`, `--top 10`, `--keep-matrices`.
Serial at N = 2,048 dominates the runtime (9 products, each several seconds or more); leave serial out of
large runs with `--variants omp,cuda-basic,cuda-tiled` if needed and quote speed-ups from smaller N.

Outputs in `usecase/results/football/<timestamp>/`: `usecase_results.csv` (one row per product plus one
per chain), `usecase_summary.json` (grids, sparsity, chains, top players by xT added), `xt_heatmaps.png`
and `xt_chain_time.png`.

A quick test on 4 World Cup 2022 matches (2-core VM, CPU only) validated every product, matched the FP64
chain to about 1e-8, and gave the same top-10 zones for serial and OpenMP.

## Limitations to state in the report

- **Sparse data at fine grids.** One tournament has about 100k moves, while a 64x32 grid has 4.2 million
  possible transitions, so most entries are zero and fine-grid xT is noisy. Use the coarse grid for
  football conclusions and the fine grids for the computational scaling; the script reports the
  transition density per grid.
- **Dense on purpose.** `M` is sparse, so a production pipeline would use sparse products or value
  iteration (matrix-vector). Dense products are used because they are the subject of this project.
- **Simple model.** No separate goal-probability model (StatsBomb xG is used directly), no distinction
  between passes and carries, and set pieces are included. These affect the football answer, not the
  kernel comparison.

## Suggested ownership

Whoever owns the main CUDA work runs the GPU sizes; the person on validation and plots owns the
heatmaps and the player table for the report.
