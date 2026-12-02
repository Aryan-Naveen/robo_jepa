#!/bin/bash
# Generic one-GPU job: sbatch [--time ..] --job-name NAME envs/job.sh <command...>   (logs/NAME_<jobid>.out)
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=180G
#SBATCH --time=04:00:00
#SBATCH --wckey=v1/model_development/ablation_and_research/general
#SBATCH --output=/home/%u/robo_jepa_main/logs/%x_%j.out
# RJ_CODE: the code directory to run from (envs/snapshot.sh makes frozen copies); default the main checkout
source "${RJ_CODE:-$HOME/robo_jepa_main}/envs/amd_env.sh"
echo "[job] $(hostname) $(date) :: $*"
"$@"
status=$?
echo "[job] exit $status $(date)"
exit $status
