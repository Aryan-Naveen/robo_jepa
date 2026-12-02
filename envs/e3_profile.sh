#!/bin/bash
# Experiment 3, per-operation profile of a 1B predictor call (handoff 4.3; experiments/profile_ops.py), at the
# benchmark's planner shape and the published tables' shape:  sbatch --job-name h_e3_profile envs/job.sh envs/e3_profile.sh
set -uo pipefail
OUT=${1:-${RJ_MAIN:-$HOME/robo_jepa_main}/outputs/e3/profile}
MODELS=${MODELS:-${RJ_MAIN:-$HOME/robo_jepa_main}/models}
VARIANTS=${VARIANTS:-"fp16 fp16+sage w8a8_fused w8a8_smooth"}
for SHAPE in "2 2" "4 5"; do
  set -- $SHAPE
  python -m experiments.profile_ops --model-size 1b --models-dir "$MODELS" --batch-size 1 4 16 64 --ctx-frames $1 \
    --horizon $2 --variants $VARIANTS --out "$OUT/1b_ctx$1_h$2.json" || echo "FAILED shape $SHAPE"
done
