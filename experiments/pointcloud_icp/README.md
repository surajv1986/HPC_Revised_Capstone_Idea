# Experiment: 3D scan alignment (ICP) on the GPU - nearest neighbours as GEMM + argmin

**Scenario.** A 3D scanner, robot or AR headset captures a new scan that must be aligned to a reference model before the next scan arrives. Iterative Closest Point (ICP; Besl & McKay 1992) repeats three steps 20-60 times:

1. match every scan point to its nearest model point;
2. solve the best rigid motion for those pairs (closed form, Horn 1987);
3. move the scan.

Step 1 is almost all of the time.

**The matrix flow.** For scan points Q (N x 3) and model points T (M x 3):

|q - t|² = |q|² + |t|² - 2 q·t,  so  D = 1 tₙᵀ - 2 Q Tᵀ

This is a GEMM with an inner dimension of **K = 3**, followed by a row argmin: the brute-force kNN-on-GEMM method of Garcia, Debreuve & Barlaud (2008). It costs 8 FLOPs per pair.

**Why it is a GPU case.** The IPL use case is a GEMM with K in the thousands: compute-bound and already fast on CPU cores. Here K = 3, so there is no reuse along K. Writing D to memory moves 4 bytes per 8 FLOPs (~1 FLOP/byte, left of every ridge point): bandwidth-bound everywhere. Keeping the running minimum in registers (an *argmin epilogue*, D never stored) makes the same arithmetic compute-bound, and N independent searches fill thousands of GPU lanes.

| Level | Where | Idea |
|---|---|---|
| L0 naive | 1 core | interleaved x,y,z, difference formula, branchy scalar argmin |
| L1 GEMM rows | 1 core | the literal GEMM: a 16 x M block of D written with the vectorised i-k-j expansion, then scanned |
| L2 fused tiled | 1 core | SoA target tiles held in cache, SIMD min per tile, D never stored |
| L3 fused + OpenMP | all cores | L2 over query blocks in parallel |
| L4 GPU materialised | GPU | D chunk (≤ 256 MB) written to device memory, then a row-argmin kernel |
| L5 GPU fused | GPU | 256-point target tiles in shared memory (float4 broadcast), argmin in registers, 1 query per thread |
| L6 GPU fused + register blocking | GPU | 4 queries per thread: one shared load feeds 4 distance evaluations, 4 independent chains |

**Transfers.** Every GPU call uploads the scan, because it moves every ICP iteration. The model is uploaded only when it changes (`PointSet::version`), so it stays resident for a whole ICP run. Index and distance come back on every call. CUDA events split each call into H2D / kernel / D2H.

**Correctness.**

- Every level is checked on 2,048 sampled scan points against a float64 brute force. Ties between equidistant model points are accepted.
- `make test-cuda` checks L4-L6 on awkward sizes: 1 point, tile edges, duplicate targets, far queries, a model that moves between calls, and D larger than one chunk.
- Clouds are centred on the model and scaled to unit extent before the search, so the float32 expansion does not lose precision. Errors are reported back in original units.

## Data

`prepare_data.py` (standard library only) downloads into `data/raw/` and writes `data/<name>.f32` (N x 3 float32), `data/summary.json` and `data/pairs.txt`. All of it is git-ignored and about 25 MB, or about 100 MB with `--big`.

| Cloud | Points | Source |
|---|---|---|
| bunny | 35,947 | Stanford 3D Scanning Repository, via [alecjacobson/common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models) |
| dragon | 125,066 | XYZ RGB Dragon (Stanford repository), same mirror |
| dragon_full (`--big`) | 3,609,600 | XYZ RGB Dragon, full scan, same mirror |
| armadillo | 172,974 | Stanford repository, via Open3D test data |
| redwood_0/1/2 | 198,835 / 137,833 / 191,397 | real RGB-D fragments of a living room (Choi, Zhou & Koltun 2015), Open3D `DemoICPPointClouds`, with reference relative poses (`init.log`) |

**Scenes.**

- **bunny, armadillo, dragon, dragon_full.** The model is the scan itself. The source scan is an independent random resampling, cropped to ~80 % by a plane, with Gaussian noise of 0.2 % of the extent, then moved by a known 12° / 4 %-of-extent motion. ICP accuracy is measured against that known motion.
- **redwood.** Two real fragments (redwood_1 → redwood_0), starting 5° / 5 cm from the reference pose. Point-to-point ICP can slide along the room's large planes and settle near, not on, that reference. Use this scene as the realistic timing workload, not as an accuracy benchmark.

## Run

```bash
python3 prepare_data.py --big        # or: make data BIG=1
make bench                           # CPU L0-L3 on the dragon scene
make cuda CUDA_ARCH=-arch=sm_120     # GPU build (RTX 50-series; sm_86 RTX 30, sm_75 T4)
make test-cuda CUDA_ARCH=-arch=sm_120
make run-cuda                        # L0-L6 benchmark, size sweep, ICP
```

The easiest route is `icp_dashboard.ipynb` inside WSL2: run all cells. Section 0 downloads, builds, tests and runs everything, then the notebook shows:

1. **ICP animation:** interactive 3D (plotly), the scan snapping onto the model.
2. **Trust:** the float64 checks.
3. **Impact:** the level ladder and full-ICP time against 0.1 s / 1 s, the GPU H2D / kernel / D2H split, and the bandwidth needed by materialised vs fused search.
4. **Scaling:** N = M from 4 k to 1 M points, with a SciPy k-d tree as the O(N log N) CPU baseline.
5. **GPU roofline.**

Engine options: `./knn_engine --help`. The main ones:

- `--scene`
- `--n` / `--m`: subsample
- `--only L`
- `--scale`
- `--icp --icp-levels 3,5,6`
- `--max-iter`: iteration limit (default 200); a run stops earlier once the RMSE stops changing
- `--max-corr`: correspondence cut-off as a fraction of the extent
- `--eval-thr`: threshold for the fitness score as a fraction of the extent (default 2 cm on `redwood`, 1 % elsewhere)

An ICP run also scores the start pose, the reference pose and the result without using the reference: fitness is the share of scan points with a model point inside the threshold, and the inlier RMSE is the RMS distance of those points. These are written to `icp_summary.csv`, and the poses to `icp_poses.csv`. On `redwood` the reference is the dataset's rough `init.log` pose, not ground truth; `compare_poses.py` compares the result with the pose published in the Open3D ICP tutorial.

## Outputs (`results/`, git-ignored)

| File | Contents |
|---|---|
| `knn_benchmark.csv` | per level: ms, G pairs/s, GFLOPS, speed-up vs L0, check result, GPU H2D/kernel/D2H ms and bytes, modelled DRAM bytes |
| `knn_scaling.csv` | per level and N: ms, G pairs/s |
| `icp_<scene>/icp_summary.csv` | per level: iterations, kNN and total ms, rotation / translation error, inlier fraction, RMSE |
| `icp_<scene>/icp_trace.csv` | per iteration: RMSE, inliers, pose error, kNN ms |
| `icp_<scene>/icp_frames.json` | model subsample and scan after selected iterations (normalised), for the 3D animation |

## Caveats

- Brute force is O(N·M). A k-d tree is O(N log M) and wins for very large clouds; the notebook shows where the crossover is on the reference machine. Brute force has no index to rebuild when the model changes, and its time is predictable.
- This is point-to-point ICP with a fixed distance cut-off. Point-to-plane ICP converges faster on planar scenes, but its nearest-neighbour step is the same and so is the HPC part.
- The modelled DRAM bytes assume the target is re-read from device memory once per thread block; L2 hits make the fused kernels' real traffic lower still.
