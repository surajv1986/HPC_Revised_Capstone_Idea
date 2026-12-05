#!/usr/bin/env bash
# Cost of disabling fused multiply-add in the CUDA kernels. Run inside WSL from the repository root:
#
#     bash scripts/gpu_extras/run_fmad_compare.sh
#
# Builds a second binary with -DMATMUL_CUDA_FMAD=ON into build-cuda-fmad/ (the normal build in build-cuda/ is untouched),
# then times the basic and tiled kernels with both binaries, alternating between them at each size so that drift
# affects both equally. Every trial is still validated against the FP64 reference. Results: results/ws-fmad-<timestamp>/.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SIZES="${SIZES:-512 1024 2048 4096}"
REPEATS="${REPEATS:-5}"
OUT="${OUT:-results/ws-fmad-$(date -u +%Y%m%dT%H%M%SZ)}"
OFF=build-cuda/matmul_bench
ON=build-cuda-fmad/matmul_bench
mkdir -p "$OUT"
note() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/status.txt"; }

[ -x "$OFF" ] || { echo "Missing $OFF (the normal CUDA build)."; exit 2; }
if [ ! -x "$ON" ]; then
    note "building $ON with MATMUL_CUDA_FMAD=ON"
    { cmake -S . -B build-cuda-fmad -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=ON -DMATMUL_CUDA_FMAD=ON -DBUILD_TESTING=OFF \
      && cmake --build build-cuda-fmad --parallel --target matmul_bench; } > "$OUT/build.log" 2>&1
    [ -x "$ON" ] || { note "BUILD FAILED, see $OUT/build.log"; exit 2; }
fi
{ echo "started_utc=$(date -u +%FT%TZ)"; echo "git_commit=$(git rev-parse --short HEAD 2>/dev/null)"; echo "sizes=$SIZES"; echo "repeats=$REPEATS"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; "$OFF" --version; "$ON" --version; } > "$OUT/run_info.txt" 2>&1

one() {  # fmad label, binary, variant, n
    local d="$OUT/runs/fmad-$1-$3-n$4"
    if "$2" --variant "$3" --n "$4" --tile 16 --seed 42 --warmup 1 --repeats "$REPEATS" --output-dir "$d" > "$OUT/$1-$3-n$4.stdout.txt" 2> "$OUT/$1-$3-n$4.stderr.txt"
    then note "fmad=$1 $3 N=$4 ok"; else note "fmad=$1 $3 N=$4 FAILED (see $OUT/$1-$3-n$4.stderr.txt)"; fi
    rm -f "$d"/*.f32 2>/dev/null
}
for n in $SIZES; do for v in cuda-basic cuda-tiled; do
    one off "$OFF" "$v" "$n"; one on "$ON" "$v" "$n"
done; done

python3 - "$OUT" <<'PY'
import csv, glob, os, statistics, sys
out = sys.argv[1]; rows = []
for d in sorted(glob.glob(os.path.join(out, "runs", "*"))):
    name = os.path.basename(d).split("-")            # fmad, on|off, cuda, basic|tiled, n<N>
    t = list(csv.DictReader(open(os.path.join(d, "timings.csv"))))
    rows.append({"fmad": name[1], "variant": "-".join(name[2:4]), "n": int(name[4][1:]), "trials": len(t),
                 "kernel_ms": statistics.median(float(x["kernel_ms"]) for x in t), "operation_ms": statistics.median(float(x["operation_ms"]) for x in t),
                 "validation_passed": all(x["validation_passed"] == "true" for x in t), "max_abs_error": t[0]["max_abs_error"],
                 "relative_frobenius_error": t[0]["relative_frobenius_error"]})
with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
k = {(r["fmad"], r["variant"], r["n"]): r["kernel_ms"] for r in rows}
print("\nvariant        N   fmad=false   fmad=true   speed-up from FMA")
for (f, v, n) in sorted(k):
    if f == "off" and ("on", v, n) in k:
        print(f"{v:12s} {n:5d} {k[(f, v, n)]:10.3f}ms {k[('on', v, n)]:9.3f}ms   {k[(f, v, n)] / k[('on', v, n)]:.2f}x")
PY
echo "Done. Results in $OUT"
