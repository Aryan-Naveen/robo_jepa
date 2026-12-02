#!/bin/bash
# Experiment 3, speed and memory of the 1B variants that exist (handoff 4.3): B = 1, 4, 16, 64 at the benchmark's
# planner shape (2 context frames, horizon 2) and at the published tables' shape (4, 5). Run inside a GPU job:
#   sbatch --job-name h_e3_bench envs/job.sh envs/e3_bench.sh [outdir]
# Variants whose kernel does not run on the machine are written as unavailable rows (experiments/kernels.py).
set -uo pipefail
OUT=${1:-${RJ_MAIN:-$HOME/robo_jepa_main}/outputs/e3/bench}
MODELS=${MODELS:-${RJ_MAIN:-$HOME/robo_jepa_main}/models}
VARIANTS=${VARIANTS:-"fp16 fp16+sage w8a8_fused w8a8_smooth w8a8_smooth+sage"}
for SHAPE in "2 2" "4 5"; do
  set -- $SHAPE
  for B in 1 4 16 64; do
    python -m experiments bench --model-size 1b --models-dir "$MODELS" --batch-size $B --ctx-frames $1 --horizon $2 \
      --variants $VARIANTS --out "$OUT/1b_ctx$1_h$2_b$B.json" || echo "FAILED shape $SHAPE B $B"
  done
done
