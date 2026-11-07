#!/bin/bash
# Submit a campaign from the repository root, creating results/ for the Slurm log files.
#   scripts/slurm/submit.sh cpu --partition=<name> [other sbatch options]
#   scripts/slurm/submit.sh gpu --partition=<name> [other sbatch options]
set -euo pipefail
cd "$(dirname "$0")/../.."
kind="${1:-}"; shift || true
case "$kind" in
  cpu) job=scripts/slurm/cpu_sweep.sbatch ;;
  gpu) job=scripts/slurm/gpu_full.sbatch ;;
  *) echo "usage: $0 cpu|gpu [sbatch options]" >&2; exit 2 ;;
esac
mkdir -p results
sbatch "$@" "$job"
