#!/bin/bash
# Full four-variant campaign on one GPU node: CUDA build + ctest, validation, pilot,
# Nsight Systems / Nsight Compute / Compute Sanitizer / perf, core grid, plots and roofline.
#
#   sbatch --partition=<gpu partition> scripts/slurm/gpu_full.sbatch
#
# Nsight Compute needs GPU performance-counter access. If profile_summary.json reports
# permission_denied (ERR_NVGPUCTRPERM), ask the cluster admins whether profiling is allowed
# for users (NVreg_RestrictProfilingToAdminUsers=0) or for a profiling partition.
#
#SBATCH --job-name=matmul-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/slurm/common.sh"
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv \
  >> "$HPC_SRC/results/slurm-${SLURM_JOB_ID:-local}-node.txt"

python3 scripts/kaggle_run.py all --max-threads 8 \
  --build-dir "$HPC_SRC/build-slurm-gpu" --output-dir "$RUN_DIR"
echo "Evidence written to $RUN_DIR"
