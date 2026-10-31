#!/bin/bash
# Shared setup for the Slurm jobs. Sourced, not executed.
# Site-specific values come from the environment so the job files stay portable:
#   HPC_MODULES   space-separated modules to load, e.g. "gcc/12 cmake/3.27 cuda/12.4 python/3.11"
#   HPC_VENV      optional Python virtualenv with requirements.txt installed
#   HPC_SRC       repository root (defaults to the submit directory)
#   HPC_MIN_CPUS  minimum CPUs required in the affinity mask (default 8; lower only for smoke tests)
set -euo pipefail

HPC_SRC="${HPC_SRC:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$HPC_SRC"
if [[ ! -f CMakeLists.txt || ! -f scripts/kaggle_run.py ]]; then
  echo "Run sbatch from the repository root or set HPC_SRC" >&2
  exit 2
fi

if [[ -n "${HPC_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  module purge
  # shellcheck disable=SC2086
  module load $HPC_MODULES
fi
if [[ -n "${HPC_VENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "$HPC_VENV/bin/activate"
fi
python3 -c "import numpy, matplotlib" 2>/dev/null || {
  echo "numpy and matplotlib are required: python3 -m pip install --user -r requirements.txt (or set HPC_VENV)" >&2
  exit 2
}

# Pin OpenMP threads to the cores Slurm allocated so the 1..8 thread sweep is stable.
export OMP_PROC_BIND=close
export OMP_PLACES=cores
unset OMP_NUM_THREADS   # the harness sets the team size per configuration

allowed=$(python3 -c "import os; print(len(os.sched_getaffinity(0)))")
echo "Job ${SLURM_JOB_ID:-local} on $(hostname): ${allowed} CPUs in affinity mask"
if (( allowed < ${HPC_MIN_CPUS:-8} )); then
  echo "Only ${allowed} CPUs allocated; the 1-8 thread sweep needs --cpus-per-task >= 8" >&2
  exit 2
fi

RUN_DIR="$HPC_SRC/results/slurm-${SLURM_JOB_ID:-local}-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$HPC_SRC/results"
{
  echo "job_id=${SLURM_JOB_ID:-}"; echo "node=$(hostname)"; echo "partition=${SLURM_JOB_PARTITION:-}"
  echo "cpus_allowed=${allowed}"; echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  lscpu 2>/dev/null | grep -E "Model name|Socket|Core|Thread|L1d|L2|L3" || true
} > "$HPC_SRC/results/slurm-${SLURM_JOB_ID:-local}-node.txt"
