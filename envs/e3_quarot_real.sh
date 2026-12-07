#!/bin/bash
# QuaRot W8A8 on the real int8 kernel (quarot_w8a8_fused) against its simulation (quarot_w8a8), SmoothQuant W8A8 and
# fp16: ms per predictor step and peak memory at the planner's shape (batch 16, 2 context frames, horizon 2), and the
# DROID holdout rollout L1 on the same clips. Run inside a GPU job:
#   sbatch --job-name q_quarot_real envs/job.sh envs/e3_quarot_real.sh [n_clips] [outdir] [variants...]
# A 16-clip pass of the real variant runs first, so a kernel or compiler problem shows within minutes.
set -uo pipefail
M=${RJ_MAIN:-$HOME/robo_jepa_main}
N=${1:-128}; OUT=${2:-$M/outputs/e3/quarot_real}; shift $(( $# > 2 ? 2 : $# ))
VARIANTS=${*:-"fp16 w8a8_smooth quarot_w8a8 quarot_w8a8_fused"}
export PATH=$HOME/.local/opt/ffmpeg/bin:$PATH
B="python -m experiments bench --model-size 1b --models-dir $M/models --batch-size 16 --ctx-frames 2 --horizon 2
   --holdout --holdout-data $M/data/droid"
$B --n-clips 16 --iters 5 --variants fp16 quarot_w8a8_fused --out "$OUT/smoke_n16.json" || echo "FAILED smoke"
# shellcheck disable=SC2086  (VARIANTS is a list)
$B --n-clips "$N" --variants $VARIANTS --out "$OUT/1b_ctx2_h2_b16_n$N.json" || echo "FAILED n$N"
