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

# The planner shells out to `ffmpeg` to write episode videos, and ffmpeg is
# neither in environment-cu128.yml nor on PATH on this cluster, so an episode
# ran to completion and then died at the video step with "Program 'ffmpeg' is
# not found". imageio-ffmpeg IS pinned in the environment and ships a static
# build, so expose that rather than depending on a system package or a module:
# it is the same binary on every node and it is versioned with the env.
if ! command -v ffmpeg >/dev/null 2>&1; then
  RJ_BIN="$RJ_ENV/rj_bin"
  if [ ! -x "$RJ_BIN/ffmpeg" ]; then
    mkdir -p "$RJ_BIN"
    _ff=$("$RJ_ENV/bin/python" -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())" 2>/dev/null || true)
    [ -n "$_ff" ] && [ -x "$_ff" ] && ln -sf "$_ff" "$RJ_BIN/ffmpeg"
  fi
  [ -x "$RJ_BIN/ffmpeg" ] && export PATH="$RJ_BIN:$PATH"
fi

# Which tree is this, and is it the one intended? Three failures in one night
# came from running this repository out of two directories: a nested clone that
# put a stray `src` package on the planner's import path, relative output paths
# that wrote finished cells into the wrong tree, and a stale checkout that
# accepted a new setting and silently ignored it. So every run states its commit,
# and refuses to start if RJ_EXPECT_COMMIT is set and does not match.
# Note the limit honestly: this cannot catch being invoked from an OLDER copy of
# this script, which is the exact shape of that third failure. Only having one
# checkout fixes that; this guards against a tree that has merely fallen behind.
RJ_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RJ_HEAD="$(git -C "$RJ_REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RJ_DIRTY="$(git -C "$RJ_REPO_ROOT" status --porcelain 2>/dev/null | head -1)"
echo "[uniform] repo=$RJ_REPO_ROOT head=$RJ_HEAD${RJ_DIRTY:+ DIRTY}"
if [ -n "${RJ_EXPECT_COMMIT:-}" ] && [ "$RJ_HEAD" != "$RJ_EXPECT_COMMIT" ]; then
  echo "[uniform] ABORT: expected commit $RJ_EXPECT_COMMIT but this tree is at $RJ_HEAD" >&2
  exit 3
fi

echo "[uniform] node=$(hostname) cpus=$RJ_THREADS mem=${SLURM_MEM_PER_NODE:-unset} gpu=${CUDA_VISIBLE_DEVICES:-unset}"

# Co-tenancy, recorded for every run so any number quoted in seconds carries the
# conditions it was measured under. This node is shared: other projects hold GPUs
# in their own allocations, and CPU-only jobs from the preemptable partition keep
# running because a GPU request never displaces them.
echo "[uniform] loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "[uniform] gpu-holders-on-node: $(squeue -h -w "$(hostname -s)" -o '%u:%b' 2>/dev/null | grep -v ':N/A' | sort | tr '\n' ' ')"
echo "[uniform] jobs-on-node: $(squeue -h -w "$(hostname -s)" -o '%u' 2>/dev/null | sort | uniq -c | tr '\n' ' ')"

# --verify-env runs the environment check instead of an experiment, under the
# same thread pinning, so what it reports is what the runs will see.
if [ "${1:-}" = "--verify-env" ]; then
  exec "$RJ_ENV/bin/python" -u ops/verify_env.py
fi

exec "$RJ_ENV/bin/python" -u ops/uniform_launch.py "$@"
