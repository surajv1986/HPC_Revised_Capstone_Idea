#!/bin/bash
# CPU-only campaign (serial + OpenMP p = 1, 2, 4, 8) on one cluster node.
# Builds, runs ctest, independent validation, pilot, perf profiling and the core grid.
#
#   sbatch --partition=<cpu partition> scripts/slurm/cpu_sweep.sbatch
#
#SBATCH --job-name=matmul-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/slurm/common.sh"

python3 scripts/kaggle_run.py all --cpu-only --max-threads 8 \
  --build-dir "$HPC_SRC/build-slurm-cpu" --output-dir "$RUN_DIR"
echo "Evidence written to $RUN_DIR"
