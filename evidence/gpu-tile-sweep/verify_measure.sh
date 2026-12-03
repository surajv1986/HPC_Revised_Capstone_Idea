#!/usr/bin/env bash
set -euo pipefail
REPO="$(pwd)"
WORK="$REPO/build-completion/tile-study"
export PATH="$REPO/.tools/cuda-linux/bin:/usr/lib/wsl/lib:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="$REPO/.tools/cuda-linux/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
ctest --test-dir "$WORK/build" --output-on-failure --parallel 1 2>&1 | tee "$WORK/ctest.log"
cd "$WORK/source"
python3 scripts/run_tile_sweep.py --binary "$WORK/build/matmul_bench" --sizes 256,512,1024 --tiles 8,16,32 --repeats 5 --output-dir "$WORK/results" 2>&1 | tee "$WORK/run.log"
