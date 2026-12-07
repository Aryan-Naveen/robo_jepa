#!/bin/bash
# Experiment 3, DROID holdout rollout L1 of 1B variants (handoff 4.3):
#   sbatch --job-name h_e3_hold envs/job.sh envs/e3_holdout.sh <n_clips> <out.json> <variant> [<variant> ...]
# The first variant is the reference of the relative column (fp16). A clip set smaller than the cached 1024 is its
# prefix (experiments/bench.py), so every row of every table is measured on the same clips.
set -uo pipefail
N=$1; OUT=$2; shift 2
export PATH=$HOME/.local/opt/ffmpeg/bin:$PATH
python -m experiments bench --model-size 1b --models-dir ${RJ_MAIN:-$HOME/robo_jepa_main}/models --holdout \
  --holdout-data ${RJ_MAIN:-$HOME/robo_jepa_main}/data/droid --n-clips "$N" --iters 3 --variants "$@" --out "$OUT"
