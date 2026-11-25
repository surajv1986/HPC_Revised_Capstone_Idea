#!/usr/bin/env bash
# macOS (Apple Silicon or Intel) equivalent of scripts/run_cpu.ps1 + scripts/build_cpu.ps1.
#
# Builds the CPU-only Release binary (V0 serial + V1 OpenMP), runs CTest and the Python
# tool tests, validates outputs against NumPy, runs the pilot/core CPU campaign and
# generates plots. CUDA (V2-V4) cannot run on a Mac and is always disabled.
#
# Why a separate script: Apple's clang has no built-in OpenMP, so CMake's
# find_package(OpenMP REQUIRED) fails unless it is pointed at Homebrew's libomp.
#
# Usage (from anywhere):
#   bash scripts/run_cpu_mac.sh                      # pilot run
#   bash scripts/run_cpu_mac.sh --mode core          # full core grid (slow)
#   bash scripts/run_cpu_mac.sh --install-deps       # brew install cmake libomp first
#   bash scripts/run_cpu_mac.sh --build-only         # configure + build + ctest only
#   bash scripts/run_cpu_mac.sh --help
#
# Works with the stock macOS bash 3.2 (no bash-4 features used). Also runs on Linux
# with GCC, which is useful for checking the script itself.

set -euo pipefail

MODE="pilot"
BUILD_DIR="build-mac"
RUN_DIR=""
PYTHON=""
INSTALL_DEPS=0
BUILD_ONLY=0
SKIP_TESTS=0
CLEAN=0
LOCALITY=0
JOBS=""

usage() {
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --mode pilot|core     Benchmark config from configs/<mode>.json (default: pilot)
  --build-dir DIR       CMake build directory (default: build-mac)
  --run-dir DIR         Result directory; must not exist (default: results/cpu-<mode>-<UTC stamp>)
  --python PATH         Python interpreter to use (default: .venv, created if needed)
  --install-deps        Run 'brew install cmake libomp' if they are missing
  --build-only          Stop after build + CTest
  --skip-tests          Skip CTest and Python unit tests
  --with-locality       Also build and test the opt-in CPU locality targets
  --clean               Delete the build directory before configuring
  --jobs N              Parallel build jobs (default: number of CPUs)
  -h, --help            Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)         MODE="${2:?--mode needs a value}"; shift 2 ;;
        --build-dir)    BUILD_DIR="${2:?--build-dir needs a value}"; shift 2 ;;
        --run-dir)      RUN_DIR="${2:?--run-dir needs a value}"; shift 2 ;;
        --python)       PYTHON="${2:?--python needs a value}"; shift 2 ;;
        --jobs)         JOBS="${2:?--jobs needs a value}"; shift 2 ;;
        --install-deps) INSTALL_DEPS=1; shift ;;
        --build-only)   BUILD_ONLY=1; shift ;;
        --skip-tests)   SKIP_TESTS=1; shift ;;
        --with-locality) LOCALITY=1; shift ;;
        --clean)        CLEAN=1; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$MODE" in pilot|core) ;; *) echo "--mode must be pilot or core" >&2; exit 2 ;; esac

if [ -t 1 ]; then BOLD=$'\033[1m'; RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; RST=$'\033[0m'
else BOLD=""; RED=""; GRN=""; YEL=""; RST=""; fi
step() { echo; echo "${BOLD}==> $*${RST}"; }
ok()   { echo "${GRN}  ok${RST}  $*"; }
warn() { echo "${YEL}  warn${RST} $*"; }
die()  { echo "${RED}ERROR:${RST} $*" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"
[ -f CMakeLists.txt ] && [ -f configs/$MODE.json ] || die "Run this from the HPC project (CMakeLists.txt / configs/$MODE.json not found in $PROJECT_ROOT)."

OS="$(uname -s)"
if [ -z "$JOBS" ]; then
    if [ "$OS" = "Darwin" ]; then JOBS="$(sysctl -n hw.ncpu)"; else JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"; fi
fi

# ---------------------------------------------------------------- 1. toolchain
step "Checking toolchain ($OS $(uname -m))"
CMAKE_OPENMP_ARGS=""
if [ "$OS" = "Darwin" ]; then
    xcode-select -p >/dev/null 2>&1 || die "Xcode Command Line Tools missing. Run: xcode-select --install"
    ok "Xcode CLT at $(xcode-select -p)"

    if command -v brew >/dev/null 2>&1; then
        BREW="$(command -v brew)"
    elif [ -x /opt/homebrew/bin/brew ]; then BREW=/opt/homebrew/bin/brew
    elif [ -x /usr/local/bin/brew ]; then BREW=/usr/local/bin/brew
    else
        die "Homebrew not found. Install it from https://brew.sh, then rerun with --install-deps."
    fi
    eval "$("$BREW" shellenv)"
    ok "Homebrew at $BREW"

    MISSING=""
    command -v cmake >/dev/null 2>&1 || MISSING="$MISSING cmake"
    "$BREW" --prefix --installed libomp >/dev/null 2>&1 || MISSING="$MISSING libomp"
    if [ -n "$MISSING" ]; then
        if [ "$INSTALL_DEPS" -eq 1 ]; then
            step "Installing:$MISSING"
            # shellcheck disable=SC2086
            "$BREW" install $MISSING
        else
            die "Missing:$MISSING. Run: brew install$MISSING   (or rerun with --install-deps)"
        fi
    fi
    LIBOMP="$("$BREW" --prefix libomp)"
    [ -f "$LIBOMP/lib/libomp.dylib" ] || die "libomp.dylib not found under $LIBOMP/lib"
    ok "libomp at $LIBOMP"

    # Apple clang needs explicit OpenMP hints; FindOpenMP will not find keg-only libomp itself.
    CXX_BIN="$(xcrun --find clang++)"
    CMAKE_OPENMP_ARGS="-DCMAKE_CXX_COMPILER=$CXX_BIN"
    OMP_FLAGS="-Xclang -fopenmp -I$LIBOMP/include"
    OMP_LIB="$LIBOMP/lib/libomp.dylib"
    ok "compiler $("$CXX_BIN" --version | head -1)"
else
    warn "Not macOS - using the system compiler's native OpenMP."
    command -v cmake >/dev/null 2>&1 || die "cmake not found on PATH."
fi
command -v cmake >/dev/null 2>&1 || die "cmake not found on PATH after install."
ok "$(cmake --version | head -1)"

# ---------------------------------------------------------------- 2. python
step "Preparing Python environment"
if [ -z "$PYTHON" ]; then
    if [ -x .venv/bin/python ]; then
        PYTHON=".venv/bin/python"
    else
        BASE_PY="$(command -v python3 || true)"
        [ -n "$BASE_PY" ] || die "python3 not found. Install with: brew install python"
        echo "  creating .venv with $BASE_PY"
        "$BASE_PY" -m venv .venv
        PYTHON=".venv/bin/python"
    fi
fi
if ! "$PYTHON" -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    echo "  installing requirements.txt into $PYTHON"
    "$PYTHON" -m pip install --upgrade pip >/dev/null
    "$PYTHON" -m pip install -r requirements.txt
fi
"$PYTHON" -c 'import numpy, matplotlib' || die "NumPy/Matplotlib unavailable for $PYTHON"
ok "$("$PYTHON" -c 'import sys,numpy,matplotlib; print(f"Python {sys.version.split()[0]}, NumPy {numpy.__version__}, Matplotlib {matplotlib.__version__}")')"
export MPLBACKEND=Agg   # headless plotting; avoids the macOS GUI backend

# ---------------------------------------------------------------- 3. build
step "Configuring CMake (Release, CUDA OFF) in $BUILD_DIR"
[ "$CLEAN" -eq 1 ] && rm -rf "$BUILD_DIR"
LOCALITY_FLAG="-DMATMUL_ENABLE_CPU_LOCALITY=OFF"
[ "$LOCALITY" -eq 1 ] && LOCALITY_FLAG="-DMATMUL_ENABLE_CPU_LOCALITY=ON"
if [ "$OS" = "Darwin" ]; then
    cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=OFF "$LOCALITY_FLAG" \
        "$CMAKE_OPENMP_ARGS" \
        "-DOpenMP_CXX_FLAGS=$OMP_FLAGS" \
        "-DOpenMP_CXX_LIB_NAMES=omp" \
        "-DOpenMP_omp_LIBRARY=$OMP_LIB"
else
    cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release -DMATMUL_ENABLE_CUDA=OFF "$LOCALITY_FLAG"
fi

step "Building with $JOBS jobs"
cmake --build "$BUILD_DIR" --config Release --parallel "$JOBS"

BINARY="$BUILD_DIR/matmul_bench"
[ -x "$BINARY" ] || BINARY="$BUILD_DIR/Release/matmul_bench"
[ -x "$BINARY" ] || die "Compiled executable was not found in $BUILD_DIR"
BINARY="$(cd "$(dirname "$BINARY")" && pwd)/$(basename "$BINARY")"
ok "binary $BINARY"

# Quick smoke test with the known 2x2 fixture ([[19,22],[43,50]]).
SMOKE_DIR="$BUILD_DIR/smoke-$(date -u +%Y%m%dT%H%M%SZ)"
"$BINARY" --variant omp --n 2 --input manual --threads 2 --warmup 1 --repeats 1 --output-dir "$SMOKE_DIR" >/dev/null \
    || die "OpenMP smoke run failed. If you see 'Library not loaded: libomp.dylib', run: brew reinstall libomp"
ok "OpenMP smoke run passed"

if [ "$SKIP_TESTS" -eq 0 ]; then
    step "Running CTest"
    ctest --test-dir "$BUILD_DIR" -C Release --output-on-failure || die "Correctness tests failed."
fi
if [ "$BUILD_ONLY" -eq 1 ]; then
    echo; echo "${GRN}${BOLD}Build-only run finished.${RST} Binary: $BINARY"; exit 0
fi

# ---------------------------------------------------------------- 4. campaign
if [ -z "$RUN_DIR" ]; then
    RUN_DIR="results/cpu-$MODE-mac-$(date -u +%Y%m%dT%H%M%SZ)"
fi
[ -e "$RUN_DIR" ] && die "Result path exists. Choose a new --run-dir to preserve earlier evidence: $RUN_DIR"
mkdir -p "$RUN_DIR"

if [ "$SKIP_TESTS" -eq 0 ]; then
    step "Python tooling tests"
    "$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v || die "Benchmark tooling checks failed."
fi

step "Independent NumPy validation"
"$PYTHON" scripts/validate.py --binary "$BINARY" --output-dir "$RUN_DIR/validation" \
    || die "Independent numerical validation failed."

step "Benchmark campaign: configs/$MODE.json"
[ "$MODE" = "core" ] && warn "core mode runs N up to 2048 with the naive O(N^3) serial kernel - expect a long run."
"$PYTHON" scripts/run_benchmarks.py --binary "$BINARY" --config "configs/$MODE.json" --output-dir "$RUN_DIR/benchmark" \
    || die "Benchmark run failed. Inspect the run metadata and saved stderr in $RUN_DIR/benchmark."

step "Plots"
"$PYTHON" scripts/plot_results.py --input "$RUN_DIR/benchmark/benchmark.csv" || die "Plot generation failed."

RUN_ABS="$(cd "$RUN_DIR" && pwd)"
echo
echo "${GRN}${BOLD}Completed CPU $MODE on $OS.${RST} Results: $RUN_ABS"
if [ "$OS" = "Darwin" ]; then
    echo "Open the folder with: open \"$RUN_ABS\""
fi
