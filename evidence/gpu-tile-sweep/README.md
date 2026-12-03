# Optional CUDA tile sensitivity study

On 25 November 2026 a bounded local study compared `cuda-tiled --tile 8`, `16` and `32` at N=256,512,1024. It preserves the frozen core configuration at tile 16. This is a separate laptop experiment, not an extension of the Kaggle timing dataset.

The host was an RTX 3050 Ti Laptop GPU (4 GiB, compute capability 8.6, UUID recorded in metadata), using Ubuntu 24.04 under WSL2, NVIDIA driver 610.60, CUDA 12.8.93 and GCC 13.3. The optimized build uses FP32 multiplication/accumulation with `--fmad=false`. NumPy 1.26.4 computes an independent FP64 reference for each input, outside the timers; BLAS and OpenMP reference-process thread variables were set to one. The CPU experiment waited until this GPU measurement window ended.

The sweep completed nine configurations and **45 measured trials**, with one warm-up and five trials per configuration. Tile order was deterministically shuffled for each N. Every warm-up and trial checks the resident and transfer-inclusive output separately against the reference. Independent NumPy comparisons also passed for all nine final measured outputs and the three N=33 preflight outputs. CTest passed 24 tests; the physical two-GPU test was skipped on this one-device host. The CUDA correctness test includes tile 8/32 partial boundaries N=1,17,33,257 and profile-API output checks. Three new Python tests passed.

| N | Tile 8 kernel ms | Tile 16 kernel ms | Tile 32 kernel ms |
| ---: | ---: | ---: | ---: |
| 256 | 0.128992 | 0.074880 | 0.104864 |
| 512 | 0.646400 | 0.516448 | 0.542464 |
| 1024 | 4.901536 | 3.741152 | 4.395968 |

Values are medians of five trials; [summary.csv](summary.csv) retains Q1, Q3, IQR and separate timing scopes. Tile 16 was fastest of the three tested choices at all three N in this session. At N=1024, tile 8 took 1.310 times the tile-16 kernel time and tile 32 took 1.175 times. [Raw trials](benchmark.csv) and [plot](tile_sweep.png) show the complete comparison.

Larger tiles increase reuse while changing block resource requirements: the 8/16/32 square blocks contain 64/256/1024 threads and their two shared-memory arrays use 512/2048/8192 bytes. The runner checks device dimensions, shared-memory capacity, kernel thread limits and nonzero occupancy feasibility before accepting a configuration. These checks establish launch feasibility; **they do not measure achieved occupancy or explain the timing difference**. No new hardware-counter or Compute Sanitizer collection was attempted. The earlier tile-16 Kaggle sanitizer results do not establish sanitizer coverage for these new tile instantiations. This single sequential sweep on one laptop does not identify a universal optimal tile or show cross-session repeatability.

Kernel times use CUDA events with resident inputs. Transfer-inclusive times use a separate H2D + launch + D2H execution and host timer. Their difference is not a direct transfer-only measurement. Reference preparation, output validation and file I/O are outside those timing scopes.

## Reproduce

From a configured CUDA checkout, build an optimized CUDA executable and run:

```bash
cmake -S . -B build-tile -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-tile --parallel 4
ctest --test-dir build-tile --output-on-failure
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_tile_sweep.py \
  --binary build-tile/matmul_bench --sizes 256,512,1024 --tiles 8,16,32 \
  --repeats 5 --output-dir results/tile-sweep-new
python3 scripts/plot_tile_sweep.py --input results/tile-sweep-new/benchmark.csv \
  --output results/tile-sweep-new/tile_sweep.png
```

Architecture 86 matches this laptop; use the architecture of another supported device for a new study. Set `CMAKE_CUDA_COMPILER` and `CUDAToolkit_ROOT` if nvcc is not on PATH. The tested project-local WSL paths and exact commands are retained in [configure.log](configure.log), [build.log](build.log) and [verify_measure.sh](verify_measure.sh). Every invocation requires a fresh output directory. Unsupported tile resources produce an explicit partial result; a missing tile-16 baseline prevents a comparison.

The measured executable was built from [source_snapshot.zip](source_snapshot.zip), SHA256 `bb2d9f33165fef7eb05874a15f96586bad38d430e1ca9da7cd02eec29284ff55`. It records base commit `4b1ea419af13979a856ce617877c6b9f549f1889` and **dirty source**, because the new experiment code was uncommitted at execution. The full source-tree digest is `7534afcced65d6ecef95ef27836a00f704cd9ad6420b2fc0b01f61c97851cf51`; executable SHA256 is `b4122a1ac5d2fef15914086aa14d8fe4a0b552b54b00e31246263c926b154971`. Extract this snapshot into a fresh directory to rebuild the exact measured sources; the current plot helper is a subsequent analysis addition.

Per-configuration commands, return codes, logs, device/input identities and both validation records are retained in `runs/` and `preflight/`. [SHA256.json](SHA256.json) hashes the compact evidence. Large binary matrices remain in the local full run directory; their hashes and sizes are indexed in [omitted_matrices.json](omitted_matrices.json). They are not contained in this compact record and cannot be reread from it.
