# Experiment: IPL 2027 auction look-alikes (GEMM on real ball-by-ball data)

**Scenario.** The IPL 2027 player auction is on 16 December 2026 at ITC Grand Goa. When a target goes to a rival franchise, the analyst needs *"who plays like the player we just lost, and is still available?"* before the next lot. They also switch lenses while bidding is live (last three seasons, death overs only, weight recent form). Each lens change rebuilds the matchup model and the similarity between every pair of players.

**Computation per lens refresh.**

| Stage | What | Cost |
|---|---|---|
| aggregate | lens-weighted balls / runs / bowler-credited dismissals per (phase, batter, bowler) | small |
| smooth | empirical-Bayes estimate for every pair: observed balls pull away from (batter phase rate) x (bowler phase factor) | small |
| features | matchup fingerprint = deviation from the league against each opponent, per phase, runs and outs, row-normalised | small once optimised (see below) |
| Xᵀ | blocked transpose of X, needed by L0-L4 as the right-hand side; L5 skips it | small |
| **GEMM** | **S = X Xᵀ** for batters (1,223 x 6,444) and bowlers (1,074 x 7,338), default lens `all_leagues_5y`: **36.2 GFLOP** | dominant on the CPU |
| top-k | best 5 look-alikes per player among active players or the official auction pool | small |

The GEMM runs at six levels (`gemm_kernels.hpp`, `gemm_cuda.cu`):

| Level | Where | Idea |
|---|---|---|
| L0 naive i-j-k | 1 CPU core | inner loop walks a column of Xᵀ (one float per cache line) |
| L1 interchange i-k-j | 1 CPU core | stride-1 rows, vectorisable AXPY |
| L2 tiled i-k-j | 1 CPU core | BI x BK x BJ cache blocks |
| L3 OpenMP + SIMD | all CPU cores | L2 + threads over output tiles + `omp simd` on 64-byte-aligned rows |
| L4 CUDA register-tiled | GPU (`make cuda`) | 64 x 64 shared-memory tile per block, 4 x 4 outputs per thread; timed **including** H2D of X, Xᵀ and D2H of S |
| L5 CUDA symmetric, X only | GPU (`make cuda`) | L4's tiles with the right-hand panel read from X itself: only X is copied (half of L4's H2D), no Xᵀ on the host, only tiles on/above the diagonal computed (about half the FLOPs) and mirrored through shared memory |

Levels 1-5 are verified against L0, and the notebook re-checks the result against NumPy float64. For L4 and L5 the CSV also splits each call into `gpu_h2d_ms`, `gpu_kernel_ms` and `gpu_d2h_ms` (CUDA events), and `kernel_gflops` is the kernel-only rate. The refresh budget is judged on the full call, because X changes with every lens and has to be copied each time.

**Budget.** These are Nielsen's response-time limits for interactive tools: 0.1 s feels instant, and 1 s keeps the user's flow. The notebook marks which level meets which.

## Data

The prepared data (`data/*.csv`, `data/summary.json`, about 8.5 MB) is committed, so a fresh clone runs without downloading anything. Only the raw Cricsheet zips in `data/raw/` are git-ignored; add them and run `make data` to rebuild.

Ball-by-ball data from [Cricsheet](https://cricsheet.org) (ODC-BY). `prepare_data.py` uses only the Python standard library and picks its input automatically:

- **All T20 leagues (preferred).** Put Cricsheet's men's JSON zips in `data/raw/cricsheet/`: `ipl`, `bbl`, `psl`, `cpl`, `sat` (SA20), `ilt` (ILT20), `mlc`, `ntb` (T20 Blast), `bpl`, `lpl`, `ssm` (Super Smash) and `t20s`, each as `<code>_male_json.zip` from <https://cricsheet.org/downloads/>. They total about 37 MB. Players are keyed by Cricsheet's registry id, so the same person is merged across leagues. T20Is are limited to games between ICC full members unless you pass `--all-t20i`.
- **IPL only (fallback).** If no zips are present, it downloads IPL 2008-2026 from the Cricsheet-derived mirror [ritesh-ojha/IPL-DATASET](https://github.com/ritesh-ojha/IPL-DATASET).

Counting conventions: wides are not balls faced, runs are off the bat, only dismissals credited to the bowler count, and super overs are skipped.

With multiple leagues the presets are `all_leagues_5y` (the default), `all_leagues_all_time`, `recent_form`, `last3_seasons`, `ipl_only`, and powerplay, middle and death overs over five seasons. Run `./auction_engine --list-lenses` to see them. `--min-balls` sets the threshold for a profile row and `--min-opp-balls` the threshold for an opponent column. Both default to 30, and together they control the GEMM size.

## Run

```bash
make bench          # download + aggregate data, build, benchmark L0-L3, sweep all lenses
make notebook       # or open auction_dashboard.ipynb (first cell installs its packages)
```

Other commands:

```bash
make run LENS=death_overs_5y            # benchmark one lens
make run POOL=auction_pool.txt          # restrict candidates to the official auction list
make run THREADS=8                      # Level 3 thread count
./auction_engine --since 2023 --half-life 1 --phases 0,1,1   # custom lens
make profile                            # Linux perf stat, L0 vs L1 cache misses
make war-room                           # top-20 look-alikes per lens -> results/war_room/war_room.html
make study                              # peaks, L3 thread scaling, L2/L3 tile sweep, roofline -> results/study/
make nsys                               # Nsight Systems timelines of L4 and L5 (needs make cuda + nsys)
```

**Study (`--study`).** For the report's scaling, locality and intensity questions: a STREAM-style triad and an FMA loop give this machine's bandwidth and compute roofs (1 thread and all threads); the full refresh is timed with L3 at 1, 2, 4, ... threads (speed-up, efficiency, Karp-Flatt serial fraction); L2 (1 thread) and L3 (all threads) run over 48 tile shapes BI x BK x BJ; and L3 runs on every preset lens for the roofline. Notebook section 4 plots all of it, with the GPU levels on a second roofline built from the card's published FP32 peak, memory bandwidth and PCIe link.

**Auction war room.** `make war-room` builds a self-contained page (no server, no Python) for the auction room: pick a batter or bowler, mark lots as *sold to rival* / *we bought*, and get replacements ranked by consensus across the lenses you select (sum of cosine over lenses / lenses where the target is profiled), with India-pathway/overseas, IPL-experience and season filters. Notebook section 1b runs the same flow with widgets; both read and write the same board JSON.

### CUDA levels L4-L5 (Linux + NVIDIA GPU, e.g. WSL2 or Kaggle T4)

```bash
make test-cuda CUDA_ARCH=-arch=sm_75     # L4 and L5 vs float64 on awkward shapes (T4 = sm_75)
make cuda      CUDA_ARCH=-arch=sm_75     # builds ./auction_engine_cuda (L0-L5)
./auction_engine_cuda --out results --repeats 5                      # L0-L5 on the default lens
./auction_engine_cuda --sweep --sweep-level 5 --out results --repeats 5   # every lens with L5
./auction_engine_cuda --only 5 --no-verify --repeats 5               # L5 only, e.g. under nsys
./auction_engine_cuda --pinned --only 5 --no-verify --out results/pinned/L5   # host matrices in pinned memory
```

`CUDA_ARCH` defaults to `-arch=native`. The easiest route on any Linux/WSL2 machine is to open `auction_dashboard.ipynb` and run all cells: section 0 does the checks, build, GPU test and runs.

On Kaggle: upload this folder (without `data/raw/`) as a dataset, start a notebook with GPU T4, then:

```python
!cp -r /kaggle/input/<your-dataset>/ipl_auction_matchups /kaggle/working/ && cd /kaggle/working/ipl_auction_matchups && nvidia-smi -L
%cd /kaggle/working/ipl_auction_matchups
!make test-cuda cuda CUDA_ARCH=-arch=sm_75
!./auction_engine_cuda --out results --repeats 5 && ./auction_engine_cuda --sweep --sweep-level 5 --out results --repeats 5
!nsys profile -o results/l5 --stats=true ./auction_engine_cuda --only 5 --no-verify --repeats 3   # optional timeline
```

Download `results/benchmark_auction.csv` and `results/lens_sweep.csv`.

The registered player list for the auction goes to franchises in the week before 16 December. Put it in `auction_pool.txt`, one Cricsheet-style name per line (for example `V Kohli`, `JJ Bumrah`). Until then, candidates are all players seen in the last two seasons.

## Outputs (`results/`, git-ignored)

| File | Contents |
|---|---|
| `benchmark_auction.csv` | per level: stage times (incl. `transpose_ms`, 0 for L5), GEMM ms, refresh ms, GFLOPS, speedups, error vs L0, GPU H2D/kernel/D2H split |
| `lens_sweep.csv` | full refresh time per preset lens with the sweep level |
| `pinned/L4`, `pinned/L5` | the GPU levels again with `--pinned` (notebook section 0) |
| `war_room/` | top-20 look-alikes per lens and `war_room.html` (`make war-room`) |
| `study/` | `machine_peaks.csv`, `thread_scaling.csv`, `tile_sweep.csv`, `roofline_points.csv` (`make study`) |
| `nsys/` | `L4.nsys-rep`, `L5.nsys-rep` timelines (`make nsys`) |
| `lookalikes.csv`, `lookalikes_by_lens.csv` | top-5 look-alikes for every profiled batter and bowler |
| `matchups_top.csv` | smoothed matchup slice used for the heat map |
| `X_*.f32`, `S_*.f32`, `matrices_*.json` | fingerprints and similarity matrices for the trust check |

## Sample runs

**Reference machine.** All report numbers, CPU and GPU, come from one machine: Windows 11 + WSL2 with a Ryzen 9 7900X and an RTX 5060 Ti. Run the notebook there inside WSL2. Numbers from other machines are kept below only as development notes.

### Windows 11 + WSL2: Ryzen 9 7900X (12 cores, 16 OpenMP threads) + RTX 5060 Ti (sm_120), 28 Nov 2026

Default lens `all_leagues_5y`, 36.2 GFLOP per refresh, median of 5 (commit `7af135a`, before the features and L5 changes below):

| Level | GEMM | Refresh | Budget |
|---|---|---|---|
| L0 naive i-j-k | 66,094 ms | 66.2 s | misses 1 s by 66x |
| L1 interchange | 2,027 ms | 2.12 s | misses 1 s |
| L2 tiled (32/32/256) | 1,626 ms | 1.72 s | misses 1 s |
| L3 OpenMP + SIMD (16 threads) | 116 ms | 209 ms | within 1 s |
| L4 CUDA (H2D 10.5 + kernel 8.0 + D2H 1.8 ms) | 20.3 ms | 114 ms | within 1 s, misses 0.1 s by 14 ms |

The L4 kernel alone runs at 4.5 TFLOPS. With the GPU the GEMM is no longer the bottleneck: building the fingerprints took 76 of the 114 ms. Three causes, fixed in the next commit:

- every refresh allocated four new ~31 MB matrices, so their pages were zeroed and faulted in again (`Matrix::resize` now keeps the buffers across refreshes and lenses);
- the bowler fingerprints were filled by walking batters for a fixed bowler, a stride of a whole model row per read (now filled in blocks of 32 bowlers, reading neighbouring cells);
- Xᵀ was built inside the features stage even for levels that do not need it (now its own stage; L5 skips it).

The output is bit-identical (same X, same look-alike lists). On a 2-vCPU Linux VM the features stage went from 119 ms to 32 ms plus 14 ms for Xᵀ. GPU numbers for L5 and the faster features stage: rerun the notebook.

### Development note: Linux VM on an M4 Mac, 4 vCPUs (not used in the report)

**All 12 competitions:** 6,675 matches and 1.5 M balls. With the default lens `all_leagues_5y`, X is 1,223 x 6,444 for batters and 1,074 x 7,338 for bowlers, which is **36.2 GFLOP** per refresh:

| Level | GEMM | Refresh | Budget |
|---|---|---|---|
| L0 naive i-j-k | 50,009 ms | 50,052 ms | misses 1 s by 50x |
| L1 interchange | 1,291 ms | 1,334 ms | misses 1 s |
| L2 tiled (32/32/256) | 1,409 ms | 1,452 ms | misses 1 s |
| L3 OpenMP + SIMD (4 threads) | 413 ms | 457 ms | within 1 s |

On the same data, `all_leagues_all_time` is 166 GFLOP and takes 2.2 s with L3. All levels match L0 exactly. Checked against NumPy float64, the max error is 2.3e-5, and the top-5 sets are identical for every batter.

**IPL only** (`ipl_only` lens, 2.6 GFLOP): L0 1.6 s, L3 34 ms.

On this machine L2's default tiles are no faster than L1, because the M4's large caches already hold the working set. Try `--tile-j 1024` or larger tiles.

## Caveats

- A fingerprint reflects outcomes against specific opponents. It does not capture batting position, fielding or price. Treat look-alikes as a shortlist, not a valuation.
- Narrow lenses (one phase, five seasons) have fewer balls per player. Smoothing pulls those players towards their phase averages, so some unexpected matches appear. Raise `--min-balls` for stricter lists.
- Fingerprints are relative to the opponents each player actually faced, with no adjustment for league strength. A BPL bowler can therefore look like Bumrah. Use the `ipl_only` lens to compare within the IPL, and treat cross-league matches as a scouting shortlist.
- Players are merged across leagues by Cricsheet registry id. Different people with the same name get a short id suffix, and pool names must match these display names.
