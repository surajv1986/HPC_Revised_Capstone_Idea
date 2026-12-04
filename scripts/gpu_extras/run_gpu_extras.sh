#!/usr/bin/env bash
# GPU-side measurements the final report is still missing. Run inside WSL from the repository root:
#
#     bash scripts/gpu_extras/run_gpu_extras.sh
#
# Needs the CUDA build from the report run (build-cuda/matmul_bench), nvidia-smi, nvcc and ncu.
# Everything is written to results/ws-gpu-extras-<timestamp>/ (results/ is git-ignored).
# Each step is independent: a failed or unavailable step is recorded in status.txt and the script goes on.
#
#   1  GPU monitoring      nvidia-smi log (utilisation, power, temperature, clock) during steps 2-3
#   2  Second session      basic + tiled kernels at N = 256..4096, five trials; tile 8 and 32 at N = 1024, 2048
#   3  Library baseline    cuBLAS SGEMM at the same sizes, resident and with copies
#   4  Nsight Compute      basic + tiled at every size, tile 8/32 at N = 1024, exported to details.csv
#   5  Nsight Compute      IPL L4/L5 and ICP L4/L5/L6 application kernels (if those engines are built)
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

BIN="${BIN:-build-cuda/matmul_bench}"
SIZES="${SIZES:-256 512 1024 2048 4096}"
REPEATS="${REPEATS:-5}"
OUT="${OUT:-results/ws-gpu-extras-$(date -u +%Y%m%dT%H%M%SZ)}"
NCU_SECTIONS="--section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats"
NCU_METRICS="--metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,gpu__time_duration.sum"

mkdir -p "$OUT"
STATUS="$OUT/status.txt"
note() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$STATUS"; }
have() { command -v "$1" >/dev/null 2>&1; }

[ -x "$BIN" ] || { echo "Missing $BIN. Build it first (cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON && cmake --build build-cuda --parallel)."; exit 2; }
have nvidia-smi || { echo "nvidia-smi not found: run this inside WSL on the GPU machine."; exit 2; }

{ echo "started_utc=$(date -u +%FT%TZ)"; echo "git_commit=$(git rev-parse --short HEAD 2>/dev/null)"; echo "binary=$BIN"
  echo "sizes=$SIZES"; echo "repeats=$REPEATS"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  "$BIN" --version 2>/dev/null; have ncu && ncu --version 2>/dev/null | head -2; have nvcc && nvcc --version | tail -1; } > "$OUT/run_info.txt" 2>&1

# ---------------------------------------------------------------- 1. GPU monitoring (covers steps 2 and 3)
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.gr,memory.used \
    --format=csv -lms 200 > "$OUT/gpu_monitor.csv" 2>/dev/null &
MON=$!
note "step 1: nvidia-smi logger started (pid $MON)"
sleep 3   # idle baseline before any work

# ---------------------------------------------------------------- 2. kernels again, plus N = 4096 and tile widths
run_kernel() {  # variant n tile
    local d="$OUT/kernels/$1-n$2-tile$3"
    mkdir -p "$d"
    if "$BIN" --variant "$1" --n "$2" --tile "$3" --seed 42 --warmup 1 --repeats "$REPEATS" --output-dir "$d" > "$d/stdout.txt" 2> "$d/stderr.txt"
    then note "step 2: $1 N=$2 tile=$3 ok"; else note "step 2: $1 N=$2 tile=$3 FAILED (see $d/stderr.txt)"; fi
}
for n in $SIZES; do run_kernel cuda-basic "$n" 16; run_kernel cuda-tiled "$n" 16; done
for n in 1024 2048; do run_kernel cuda-tiled "$n" 8; run_kernel cuda-tiled "$n" 32; done

# ---------------------------------------------------------------- 3. cuBLAS baseline
if have nvcc; then
    if nvcc -O3 -o build-cuda/cublas_baseline scripts/gpu_extras/cublas_baseline.cpp -lcublas > "$OUT/cublas_build.txt" 2>&1 \
       && build-cuda/cublas_baseline "$REPEATS" $SIZES > "$OUT/cublas_baseline.csv" 2> "$OUT/cublas_stderr.txt"
    then note "step 3: cuBLAS baseline ok"; else note "step 3: cuBLAS baseline FAILED (see $OUT/cublas_build.txt, cublas_stderr.txt)"; fi
else note "step 3: skipped, nvcc not found"; fi

sleep 3
kill "$MON" 2>/dev/null; wait "$MON" 2>/dev/null
note "step 1: nvidia-smi logger stopped ($(wc -l < "$OUT/gpu_monitor.csv") samples)"

# ---------------------------------------------------------------- 4. Nsight Compute on the core kernels
export_ncu() {  # capture path without extension
    local rep=""
    for ext in ncu-repz ncu-rep; do [ -s "$1.$ext" ] && rep="$1.$ext"; done
    [ -n "$rep" ] && ncu --import "$rep" --page details --csv --print-units base > "$(dirname "$1")/details.csv" 2> "$(dirname "$1")/export_stderr.txt"
}
ncu_kernel() {  # variant n tile
    local d="$OUT/ncu/$1-n$2-tile$3"
    mkdir -p "$d"
    ncu --profile-from-start off --clock-control none $NCU_SECTIONS $NCU_METRICS --devices 0 --export "$d/capture" \
        "$BIN" --variant "$1" --n "$2" --threads 1 --tile "$3" --seed 42 --input random --warmup 1 --repeats 1 \
        --atol 0.001 --rtol 0.001 --output-dir "$d/application" --profile-only --profile-scope kernel > "$d/profile_stdout.txt" 2> "$d/profile_stderr.txt"
    if export_ncu "$d/capture" && [ -s "$d/details.csv" ]; then note "step 4: ncu $1 N=$2 tile=$3 ok"; else note "step 4: ncu $1 N=$2 tile=$3 FAILED (see $d/profile_stdout.txt)"; fi
}
if have ncu; then
    for n in $SIZES; do ncu_kernel cuda-basic "$n" 16; ncu_kernel cuda-tiled "$n" 16; done
    ncu_kernel cuda-tiled 1024 8; ncu_kernel cuda-tiled 1024 32
else note "step 4: skipped, ncu not found"; fi

# ---------------------------------------------------------------- 5. Nsight Compute on the application kernels
ncu_app() {  # label, launch count, working directory, command...
    local label="$1" launches="$2" wd="$3"; shift 3
    local d; d="$(pwd)/$OUT/ncu-apps/$label"
    mkdir -p "$d"
    ( cd "$wd" && ncu --clock-control none $NCU_SECTIONS $NCU_METRICS --launch-count "$launches" --export "$d/capture" "$@" > "$d/profile_stdout.txt" 2> "$d/profile_stderr.txt" )
    if export_ncu "$d/capture" && [ -s "$d/details.csv" ]; then note "step 5: ncu $label ok"; else note "step 5: ncu $label FAILED (see $d/profile_stdout.txt)"; fi
}
if have ncu; then
    IPL=experiments/ipl_auction_matchups
    if [ -x "$IPL/auction_engine_cuda" ]; then
        for L in 4 5; do ncu_app "ipl-L$L" 2 "$IPL" ./auction_engine_cuda --only "$L" --no-verify --repeats 1 --warmup 0 --out "$(pwd)/$OUT/ncu-apps/ipl-L$L/run"; done
    else note "step 5: IPL skipped, $IPL/auction_engine_cuda not built (make cuda)"; fi
    ICP=experiments/pointcloud_icp
    if [ -x "$ICP/knn_engine_cuda" ]; then
        for L in 4 5 6; do ncu_app "icp-L$L" 4 "$ICP" ./knn_engine_cuda --scene dragon --only "$L" --no-verify --repeats 1 --out "$(pwd)/$OUT/ncu-apps/icp-L$L/run"; done
    else note "step 5: ICP skipped, $ICP/knn_engine_cuda not built (make cuda)"; fi
fi

echo "finished_utc=$(date -u +%FT%TZ)" >> "$OUT/run_info.txt"
echo
echo "Done. Results in $OUT"
echo "Summary of steps:"; cat "$STATUS"
