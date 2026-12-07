#!/bin/bash
# Submit every arm for one distilled 22M draft:  envs/distilled_arms.sh <run name under outputs/distill/>
# Freezes the run's best checkpoint in outputs/distill/<run>/final (with the encoder linked, so it also loads as a
# planner on its own), then: ranking agreement on the held-out seeds; the cascade and the draft alone at N = 64 and
# 16 on the benchmark seeds (two planner-noise replicates); both at N = 64 on the extension seeds 20-49.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"; cd "$MAIN"
v=$1; src=outputs/distill/$v; final=$MAIN/$src/final
[ -e "$src/done.json" ] || { echo "$v: training has not finished" >&2; exit 1; }
if [ ! -d "$final" ]; then
  best=$src/checkpoint_best; [ -d "$best" ] || best=$src/checkpoint
  cp -r "$best" "$final"; ln -s "$MAIN/models/vjepa2_1_vitG_384.pt" "$final/encoder.pth.tar"; echo "$best" > "$final/SOURCE"
fi
SNAP=${RJ_CODE:?set RJ_CODE to a code snapshot}
sbatch --parsable --job-name "d_agree_$v" --time=02:00:00 --export=ALL,RJ_CODE="$SNAP" "$SNAP/envs/job.sh" \
  python -m experiments.distill agree --data "$MAIN"/outputs/ctx/eval_CoffeeMachine "$MAIN"/outputs/ctx/eval_Toaster \
  "$MAIN"/outputs/ctx/eval_Accessory --models-dir "$MAIN/models" --drafts "22m=$final" --samples 16 64 256 \
  --out "$MAIN/outputs/distill/agree_heldout_$v.json"
C="--attn sdpa --defer-camera-rendering"
for OBS in CoffeeMachine Toaster Accessory; do
  for N in 64 16; do NN=$(printf %04d $N)
    for REP in "" r; do OFF=""; [ "$REP" = r ] && OFF="--planner-seed-offset 1000"
      envs/submit.sh d4$REP/${v}_1b_$OBS/n$NN --model-size 1b $C --obstacle-class $OBS --samples $N --cascade-draft 22m \
        --cascade-draft-checkpoint "$final" --rescore $((N / 4)) $OFF
      envs/submit.sh d4$REP/${v}_$OBS/n$NN --model-size 22m --checkpoint-dir "$final" $C --obstacle-class $OBS --samples $N $OFF
    done
  done
  for S in 20 30 40; do
    envs/submit.sh dx/${v}_1b_$OBS/s$S/n0064 --model-size 1b $C --obstacle-class $OBS --samples 64 --cascade-draft 22m \
      --cascade-draft-checkpoint "$final" --rescore 16 --seed $S
    envs/submit.sh dx/${v}_$OBS/s$S/n0064 --model-size 22m --checkpoint-dir "$final" $C --obstacle-class $OBS --samples 64 --seed $S
  done
done
