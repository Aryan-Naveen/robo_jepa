#!/bin/bash
# Uniform launcher for every RoboJEPA run in this study.
#
# Pins the thread count to the job's own core allocation and sets the offscreen
# GL backend, then hands the remaining arguments to `python -m experiments`.
# Usage, inside an sbatch job:
#   ops/run_uniform.sh run --task obstacle_reach --model-size 1b --samples 64 ...
set -euo pipefail

: "${RJ_ENV:=/orcd/pool/006/yutong12/sw/envs/robojepa-sim}"
: "${RJ_MODELS:=/orcd/pool/006/yutong12/robojepa/models_scaling}"

# One source of truth for the core count: what Slurm actually gave this job.
RJ_THREADS="${SLURM_CPUS_PER_TASK:-${RJ_THREADS:-8}}"
export RJ_THREADS
export OMP_NUM_THREADS="$RJ_THREADS" MKL_NUM_THREADS="$RJ_THREADS"
export OPENBLAS_NUM_THREADS="$RJ_THREADS" NUMEXPR_NUM_THREADS="$RJ_THREADS"
export VECLIB_MAXIMUM_THREADS="$RJ_THREADS"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
export PYTHONHASHSEED=0

echo "[uniform] node=$(hostname) cpus=$RJ_THREADS mem=${SLURM_MEM_PER_NODE:-unset} gpu=${CUDA_VISIBLE_DEVICES:-unset}"

# --verify-env runs the environment check instead of an experiment, under the
# same thread pinning, so what it reports is what the runs will see.
if [ "${1:-}" = "--verify-env" ]; then
  exec "$RJ_ENV/bin/python" -u ops/verify_env.py
fi

exec "$RJ_ENV/bin/python" -u ops/uniform_launch.py "$@"
