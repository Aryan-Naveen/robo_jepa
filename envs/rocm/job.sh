#!/bin/bash
# One-GPU Slurm job: sbatch [--time ..] --job-name NAME envs/rocm/job.sh <command...>
# Submit from the repo root; the log is logs/NAME_<job id>.out (create logs/ first).
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=180G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Site options (a wckey, a partition): SBATCH_* variables in envs/local.sh, see envs/rocm/README.md.
# RJ_CODE: the code directory to run from, when it is not the directory the job was submitted from.
source "${RJ_CODE:-$SLURM_SUBMIT_DIR}/envs/rocm/env.sh"
echo "[job] $(hostname) $(date) :: $*"
"$@"
status=$?
echo "[job] exit $status $(date)"
exit $status
