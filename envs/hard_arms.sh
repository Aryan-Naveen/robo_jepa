#!/bin/bash
# Submit the hard-setting arms for one distilled 22M draft:  envs/hard_arms.sh <run name under outputs/distill/>
# Hard setting (an extension beyond the handoff): Toaster, horizon 5, 12 planning steps, CEM 5 then 3 iterations,
# N = 128, seeds 0-29 (and 30-59 under outputs/hardx). Freezes the run's best checkpoint in outputs/distill/<run>/final, then: ranking agreement on
# the held-out hard contexts (seeds 0-24), the cascade 128 -> 32 with 1B, and the draft alone at N = 128.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"; cd "$MAIN"
v=$1; src=outputs/distill/$v; final=$MAIN/$src/final
[ -e "$src/done.json" ] || { echo "$v: training has not finished" >&2; exit 1; }
if [ ! -d "$final" ]; then
  best=$src/checkpoint_best; [ -d "$best" ] || best=$src/checkpoint
  cp -r "$best" "$final"; ln -s "$MAIN/models/vjepa2_1_vitG_384.pt" "$final/encoder.pth.tar"; echo "$best" > "$final/SOURCE"
fi
SNAP=${RJ_CODE:?set RJ_CODE to a code snapshot}
EV=""; for s in 0 5 10 15 20; do EV="$EV $MAIN/outputs/hard/1b_n0128_ctx/s$s"; done
[ -e "$MAIN/outputs/distill/agree_hard_$v.json" ] || \
sbatch --parsable --job-name "d_agree_hard_$v" --time=04:00:00 --export=ALL,RJ_CODE="$SNAP" "$SNAP/envs/job.sh" \
  python -m experiments.distill agree --data $EV --models-dir "$MAIN/models" --drafts "22m=$final" --samples 128 \
  --rescore 32 --elites 4 --max-groups 300 --out "$MAIN/outputs/distill/agree_hard_$v.json"
C="--preset legacy --obstacle-class Toaster --planning-steps 12 --horizon 5 --cem-iterations 5 --later-cem-iterations 3 --reach-min-distance 0.15 --flops off --defer-camera-rendering --trials 5 --samples 128"
# SEEDS: first seed of each five-episode job. hardx: the added seeds 30-59; hardy: 60-99 and 200-299 (plan section 11).
# CASCADE=0 submits the draft-alone arm only.
for S in ${SEEDS:-0 5 10 15 20 25 30 35 40 45 50 55}; do
  D=hard; [ $S -ge 30 ] && D=hardx; [ $S -ge 60 ] && D=hardy
  [ "${CASCADE:-1}" = 1 ] && envs/submit.sh $D/${v}_1b_n0128/s$S --model-size 1b $C --cascade-draft 22m \
    --cascade-draft-checkpoint "$final" --rescore 32 --seed $S
  envs/submit.sh $D/${v}_n0128/s$S --model-size 22m --checkpoint-dir "$final" $C --seed $S
done
