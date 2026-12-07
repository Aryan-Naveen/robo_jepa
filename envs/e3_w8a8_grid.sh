#!/bin/bash
# W8A8 on the real int8 kernel, by where the outlier fix is applied (experiments/tests/test_e3_w8a8_grid.py):
#   A w8a8_fused  B w8a8_smooth  C w8a8_smoothon  D w8a8_smoothboth
#   E quarot_w8a8_fused_offline  F quarot_w8a8_fused_online  G quarot_w8a8_fused
#   H quarot_w8a8_smoothboth_fused_offline (D then E), quarot_w8a8_smoothboth_fused (D then G)
# Run inside a GPU job:   sbatch --job-name q_grid_real envs/job.sh envs/e3_w8a8_grid.sh <part> [n_clips] [outdir]
#   real   ms per predictor step, peak memory and DROID holdout rollout L1 of fp16 and A-H on the same clips
#   sim    the simulated counterparts of E, F, G on the same clips: the real kernel has to reproduce their L1
#   cost   the step time of each variant with each of its run-time steps knocked out (experiments/online_cost.py)
#   VARIANTS="..." overrides the variant list of a part; SUFFIX=+sage runs every variant with SageAttention;
#   RJ_HADAMARD=tensor|pow2 forces the fallback transform / QuaRot's kernel recipe (TAG names the output files).
set -uo pipefail
M=${RJ_MAIN:-$HOME/robo_jepa_main}
PART=${1:?real, sim or cost}; N=${2:-128}; OUT=${3:-$M/outputs/e3/w8a8_grid}
export PATH=$HOME/.local/opt/ffmpeg/bin:$PATH
S=${SUFFIX:-}; TAG=${TAG:-}
REAL="fp16$S w8a8_fused$S w8a8_smooth$S w8a8_smoothon$S w8a8_smoothboth$S quarot_w8a8_fused_offline$S quarot_w8a8_fused_online$S quarot_w8a8_fused$S quarot_w8a8_smoothboth_fused_offline$S quarot_w8a8_smoothboth_fused$S"
SHAPE="--model-size 1b --models-dir $M/models --batch-size 16 --ctx-frames 2 --horizon 2"
B="python -m experiments bench $SHAPE --holdout --holdout-data $M/data/droid --n-clips $N"
# shellcheck disable=SC2086  (the variant lists are lists)
case $PART in
  real) $B --variants ${VARIANTS:-$REAL} --out "$OUT/real${TAG}_n$N.json" || echo "FAILED real" ;;
  sim)  $B --iters 3 --variants ${VARIANTS:-fp16 quarot_w8a8_offline quarot_w8a8_online quarot_w8a8} \
          --out "$OUT/sim${TAG}_n$N.json" || echo "FAILED sim" ;;
  cost) python -m experiments.online_cost $SHAPE --variants ${VARIANTS:-$REAL} --out "$OUT/cost${TAG}.json" || echo "FAILED cost" ;;
  *) echo "unknown part $PART" >&2; exit 2 ;;
esac
