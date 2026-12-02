#!/bin/bash
# CPU-only job (the simulator needs no GPU): sbatch --job-name NAME envs/job_cpu.sh <command...>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --wckey=v1/model_development/ablation_and_research/general
#SBATCH --output=/home/%u/robo_jepa_main/logs/%x_%j.out
source "$HOME/robo_jepa_main/envs/amd_env.sh"
echo "[job] $(hostname) $(date) :: $*"
"$@"
status=$?
echo "[job] exit $status $(date)"
exit $status
