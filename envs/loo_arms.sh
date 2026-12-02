#!/bin/bash
# Evaluate a leave-one-obstacle-out draft on the obstacle it never saw:  envs/loo_arms.sh <Obstacle>
# (run outputs/distill/loo_<Obstacle>, trained on the other two obstacles). Ranking agreement on every saved
# context of that obstacle (held-out seeds 10-19 and seeds 100-139, none of which this draft trained on), beside
# the released 22M and the draft trained on all three obstacles; the cascade and the draft alone at N = 64 on the
# obstacle's benchmark seeds (two planner-noise replicates) and extension seeds 20-49.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"; cd "$MAIN"
OBS=$1; v=loo_$OBS; src=outputs/distill/$v; final=$MAIN/$src/final
[ -e "$src/done.json" ] || { echo "$v: training has not finished" >&2; exit 1; }
if [ ! -d "$final" ]; then
  best=$src/checkpoint_best; [ -d "$best" ] || best=$src/checkpoint
  cp -r "$best" "$final"; ln -s "$MAIN/models/vjepa2_1_vitG_384.pt" "$final/encoder.pth.tar"; echo "$best" > "$final/SOURCE"
fi
SNAP=${RJ_CODE:?set RJ_CODE to a code snapshot}
sbatch --parsable --job-name "d_agree_$v" --time=03:00:00 --export=ALL,RJ_CODE="$SNAP" "$SNAP/envs/job.sh" \
  python -m experiments.distill agree --data "$MAIN/outputs/ctx/eval_$OBS" "$MAIN/outputs/ctx/train_$OBS" \
  --models-dir "$MAIN/models" --drafts 22m "22m=$final" "22m=$MAIN/outputs/distill/${ALL_RUN:-feat}/final" \
  --samples 16 64 --out "$MAIN/outputs/distill/agree_loo_$OBS.json"
C="--attn sdpa --defer-camera-rendering"
for REP in "" r; do OFF=""; [ "$REP" = r ] && OFF="--planner-seed-offset 1000"
  envs/submit.sh d4$REP/${v}_1b_$OBS/n0064 --model-size 1b $C --obstacle-class $OBS --samples 64 --cascade-draft 22m \
    --cascade-draft-checkpoint "$final" --rescore 16 $OFF
  envs/submit.sh d4$REP/${v}_$OBS/n0064 --model-size 22m --checkpoint-dir "$final" $C --obstacle-class $OBS --samples 64 $OFF
done
for S in 20 30 40; do
  envs/submit.sh dx/${v}_1b_$OBS/s$S/n0064 --model-size 1b $C --obstacle-class $OBS --samples 64 --cascade-draft 22m \
    --cascade-draft-checkpoint "$final" --rescore 16 --seed $S
  envs/submit.sh dx/${v}_$OBS/s$S/n0064 --model-size 22m --checkpoint-dir "$final" $C --obstacle-class $OBS --samples 64 --seed $S
done
