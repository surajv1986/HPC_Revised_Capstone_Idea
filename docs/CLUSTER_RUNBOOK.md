# IIT Bombay cluster runbook (Slurm)

Two jobs cover the parts of the abstract that a laptop, WSL2 or Kaggle cannot:

| Job | Covers | Why the cluster |
|---|---|---|
| `scripts/slurm/cpu_sweep.sbatch` | serial + OpenMP at p = 1, 2, 4, 8, `perf stat` cache counters | Needs at least 8 cores in the affinity mask; Kaggle and the team VMs expose 2-4 vCPUs, and `run_benchmarks.py` silently drops thread counts above the allowance |
| `scripts/slurm/gpu_full.sbatch` | all four variants, Nsight Systems, Nsight Compute, Compute Sanitizer, perf, core grid | Native Linux GPU driver; Nsight Compute and Compute Sanitizer are blocked under WSL2/WDDM |

Both call `scripts/kaggle_run.py all` (the stage runner is not Kaggle-specific), so the evidence layout is the same as a Kaggle run.

## One-time setup on the login node

```bash
git clone <repo> && cd <repo>
module avail gcc cmake cuda python        # pick versions; CUDA >= 12 with a GCC it supports
export HPC_MODULES="gcc/<ver> cmake/<ver> cuda/<ver> python/<ver>"
python3 -m venv ~/venvs/matmul && source ~/venvs/matmul/bin/activate
python3 -m pip install -r requirements.txt
export HPC_VENV=~/venvs/matmul
sinfo -s                                  # find the CPU and GPU partition names
```

`HPC_MODULES` and `HPC_VENV` are read by `scripts/slurm/common.sh`, so they must be exported in the shell that runs `sbatch` (Slurm forwards the environment by default).

## Submit

```bash
scripts/slurm/submit.sh cpu --partition=<cpu partition>
scripts/slurm/submit.sh gpu --partition=<gpu partition>
squeue -u $USER
```

`submit.sh` creates `results/` (needed for the Slurm log files) before calling `sbatch`. Extra arguments are passed to `sbatch`, e.g. `--account=...`, `--time=...` or `--gres=gpu:<type>:1`.

## What each job records

* `results/slurm-<job>-node.txt`: node, partition, allocated CPUs, git commit, `lscpu` cache sizes and, for GPU jobs, `nvidia-smi` name, compute capability and driver. Use this for the report's hardware table and the roofline peaks.
* `results/slurm-<job>-<timestamp>/`: build logs and ctest, independent validation, pilot, `profiles/profile_summary.json`, core `benchmark.csv`, `plots/`.
* `OMP_PROC_BIND=close` and `OMP_PLACES=cores` are set so each thread count runs on distinct allocated cores; `metadata.json` from each run echoes these.

## Checks before using the results

1. `profiles/profile_summary.json`: `ncu` and `sanitizer` records should be `completed`. `permission_denied` on `ncu` means GPU counters are restricted to admins (ERR_NVGPUCTRPERM); ask the cluster admins whether users may profile (`NVreg_RestrictProfilingToAdminUsers=0`) or whether a profiling partition exists. Do not try to work around it.
2. `perf` records: `permission_denied` means `kernel.perf_event_paranoid` is too strict for user counting; ask the admins, or report the CPU cache analysis as unavailable.
3. Core `benchmark.csv`: OpenMP rows exist for `threads_actual` 1, 2, 4 and 8.
4. Keep `--exclusive` on the CPU job (or request a whole node) so other jobs do not share the cores during timing.

## Local smoke test without Slurm

On a machine with fewer than 8 CPUs the guard in `common.sh` stops the job. For a quick syntax and pipeline check only:

```bash
HPC_MIN_CPUS=2 bash scripts/slurm/cpu_sweep.sbatch
```

Results from such a run must not be used for the thread-scaling figures.
