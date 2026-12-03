#!/usr/bin/env bash
# Hardware-counter comparison of GEMM loop orders with Linux `perf stat`.
#
# Each level runs in its own process (--only L --no-verify) so the counters
# belong to one kernel. Loading the data and building the matchup model are
# identical across levels, so the difference between rows is the GEMM.
#
# Usage:
#   scripts/profile_perf.sh                       # default lens, levels 0 and 1
#   LEVELS="0 1 2 3" scripts/profile_perf.sh
#   LENS=recent_form scripts/profile_perf.sh
#
# Output: perf/perf_level<L>_<lens>.txt (raw) and perf/perf_summary.csv
#
# If counters are blocked:  sudo sysctl kernel.perf_event_paranoid=1
# macOS has no perf; use Instruments instead, for example:
#   xcrun xctrace record --template 'CPU Counters' --launch -- ./auction_engine --only 0 --no-verify
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

BIN="./auction_engine"
LEVELS="${LEVELS:-0 1}"
LENS="${LENS:-}"
REPEATS="${REPEATS:-3}"
OUT="${OUT:-perf}"
EVENTS="${EVENTS:-L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,instructions,cycles}"

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "perf stat is Linux-only. On macOS use Instruments (see header of this script)." >&2
    exit 1
fi
if ! command -v perf >/dev/null 2>&1; then
    echo "perf not found. Install it, e.g. sudo apt install linux-tools-common linux-tools-\$(uname -r)" >&2
    exit 1
fi
[[ -x "$BIN" ]] || make -C "$HERE" auction_engine
[[ -f data/matchups.csv ]] || make -C "$HERE" data

mkdir -p "$OUT"
TAG="${LENS:-default}"
LENS_ARGS=()
[[ -n "$LENS" ]] && LENS_ARGS=(--lens "$LENS")

SUMMARY="$OUT/perf_summary.csv"
echo "workload,level,event,count" > "$SUMMARY"

for L in $LEVELS; do
    RAW="$OUT/perf_level${L}_${TAG}.txt"
    echo ">>> perf stat, level $L ($TAG)"
    # -x, gives machine-readable CSV: value,unit,event,run-time,pct,...
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" perf stat -x, -e "$EVENTS" -o "$RAW" -- \
        "$BIN" "${LENS_ARGS[@]}" --only "$L" --no-verify --repeats "$REPEATS" --naive-repeats "$REPEATS" \
        --warmup 0 --out "$OUT/run_level${L}" > "$OUT/stdout_level${L}_${TAG}.txt"
    awk -F, -v w="$TAG" -v l="$L" '
        /^#/ || NF < 3 { next }
        { v = $1; if (v ~ /not (supported|counted)/) v = ""; printf "%s,%s,%s,%s\n", w, l, $3, v }
    ' "$RAW" >> "$SUMMARY"
done

echo
echo "Summary ($SUMMARY):"
python3 - "$SUMMARY" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
levels = sorted({r["level"] for r in rows}, key=int)
events = []
for r in rows:
    if r["event"] not in events:
        events.append(r["event"])
val = {(r["level"], r["event"]): (int(r["count"]) if r["count"] else None) for r in rows}
w = max(len(e) for e in events) + 2
print("event".ljust(w) + "".join(f"L{l:>17}" for l in levels))
for e in events:
    print(e.ljust(w) + "".join(f"{val[(l, e)]:>18,}" if val.get((l, e)) is not None else f"{'n/a':>18}" for l in levels))
def ratio(l, num, den):
    a, b = val.get((l, num)), val.get((l, den))
    return a / b if a is not None and b else None
print()
for l in levels:
    ipc = ratio(l, "instructions", "cycles")
    l1 = ratio(l, "L1-dcache-load-misses", "L1-dcache-loads")
    parts = [f"IPC {ipc:.2f}" if ipc else "IPC n/a", f"L1 miss rate {100 * l1:.2f}%" if l1 else "L1 miss rate n/a"]
    print(f"L{l}: " + ", ".join(parts))
if "0" in levels and "1" in levels:
    for e in ("L1-dcache-load-misses", "LLC-load-misses", "cycles"):
        a, b = val.get(("0", e)), val.get(("1", e))
        if a and b:
            print(f"{e}: i-j-k / i-k-j = {a / b:.1f}x")
PY
