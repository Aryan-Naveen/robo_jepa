#!/bin/bash
# Bit-identity of the RoPE modes on a GPU: the unit tests under fp16 autocast, then the released checkpoints'
# rollouts of experiments/rope_check.py against the reference dump of unmodified code.
# usage: envs/rope_identity.sh <outdir holding unmodified/> [size...]
out=$1; shift; sizes=("$@"); [ ${#sizes[@]} -eq 0 ] && sizes=(22m 1b)
RJ_ROPE_TEST_DEVICE=cuda python -m unittest experiments.tests.test_rope_cache 2>&1 | tail -4 | tee "$out/unit_tests_cuda.txt"
for mode in off tables fused keys; do
  RJ_ROPE=$mode python -m experiments.rope_check dump --out "$out/$mode" --sizes "${sizes[@]}" | grep -E "rollouts|Error|error"
  echo "== $mode"
  python -m experiments.rope_check compare "$out/unmodified" "$out/$mode" --out "$out/$mode.txt"
done
