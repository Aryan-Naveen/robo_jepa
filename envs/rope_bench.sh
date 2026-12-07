#!/bin/bash
# The fp16 predictor-step benchmark over batch sizes and the two planning shapes, for the given model sizes.
# usage: [MODES="off tables fused keys"] [BATCHES="1 4"] envs/rope_bench.sh <outdir> <size>...
# With MODES, each configuration is timed once per RoPE mode (RJ_ROPE) back to back on the job's GPU, into
# <outdir>/<mode>/; without, once into <outdir> with the environment as it is (unmodified code).
out=$1; shift
for size in "$@"; do
  for shape in "2 2" "4 5"; do
    read -r ctx hor <<< "$shape"
    for b in ${BATCHES:-1 4 16 64}; do
      for mode in ${MODES:-none}; do
        dir=$out; [ "$mode" != none ] && { dir=$out/$mode; export RJ_ROPE=$mode; }
        mkdir -p "$dir"
        echo -n "$size ctx $ctx h $hor b $b $mode "
        python -m experiments bench --model-size "$size" --models-dir models --batch-size "$b" --ctx-frames "$ctx" \
          --horizon "$hor" --variants fp16 --out "$dir/${size}_ctx${ctx}_h${hor}_b${b}.json" 2>&1 | grep -E "^\| fp16|Error|error"
      done
    done
  done
done
