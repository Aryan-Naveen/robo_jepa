#!/bin/bash
# One command per stage of "Optimizing Planning Efficiency in RoboJEPA". Run from anywhere; everything is written
# under outputs/reproduce/ (override with OUT=<dir>) and every GPU stage resumes where it stopped.
#
#   ./reproduce.sh            the report's tables and figures from the result files in the repo   (no GPU, 1 min)
#   ./reproduce.sh setup      check the environment and download the 22M and 1B predictors and the encoder
#   ./reproduce.sh smoke      one episode of the 1B alone and of the combined planner              (GPU, ~5 min)
#   ./reproduce.sh bench      time per predictor call of every 8-bit recipe and RoPE level         (GPU, ~5 min)
#   ./reproduce.sh distill    record the 1B's planning queries and distill the 22M drafter on them (GPU, hours)
#   ./reproduce.sh episodes   the four planners of the report on the short-horizon task            (GPU, hours)
#   ./reproduce.sh distill-long   the same distillation for the long-horizon task                  (GPU, a day)
#   ./reproduce.sh long       the long-horizon planners: 1B, 22M and drafter + 1B                  (GPU, hours)
#   ./reproduce.sh all        every stage above, then the tables and figures                       (GPU, days)
#
# Settings (environment variables):
#   EPISODES=10        episodes per obstacle and planner in `episodes` (seeds 10, 11, ...). FULL=1 runs the report's
#                      150 per planner instead: seeds 10-49 and a second planner-noise replicate of seeds 10-19
#   LONG_EPISODES=5    episodes per planner in `long` (seeds 0, 1, ...; the report uses 200)
#   OBSTACLES="CoffeeMachine Toaster Accessory"
#   DRAFT=<dir>        a distilled 22M checkpoint directory; default: the one `distill` wrote, else the released 22M
#   LONG_DRAFT=<dir>   the same for `long`; default: the one `distill-long` wrote, else only the released 22M runs
#   DISTILL_EPISODES=35  DISTILL_VAL=5  DISTILL_STEPS=4000     size of `distill` (episodes per obstacle)
#   LONG_DISTILL_EPISODES=55  LONG_DISTILL_VAL=10  LONG_DISTILL_STEPS=2000     size of `distill-long`
#   ATTN=sage|sdpa     attention kernel; default sage where SageAttention runs (NVIDIA), else sdpa
#   HOLDOUT=<dir>      `bench`: converted DROID holdout clips, to add the prediction-error column
#                      (envs/fetch_droid_holdout.py)
#   RUN_ARGS="..."     extra options for every `python -m experiments run`
#   PYTHON=python
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PYTHON:-python}
OUT=${OUT:-outputs/reproduce}
MODELS=${MODELS:-models}
OBSTACLES=${OBSTACLES:-CoffeeMachine Toaster Accessory}
RUN_ARGS=${RUN_ARGS:-}
W8A8=quarot_w8a8_fused   # the report's recipe: Hadamard rotations, offline and online, on the int8 kernel
# the long-horizon task: toaster, plans 5 steps ahead, 12 decisions, 128 candidates, CEM 5 then 3 iterations
LONG="--preset legacy --obstacle-class Toaster --planning-steps 12 --horizon 5 --cem-iterations 5 --later-cem-iterations 3 --reach-min-distance 0.15 --flops off --samples 128"
mkdir -p "$OUT"

say() { echo; echo "== $* =="; }

attention() {  # the attention kernel every run uses
  [ -n "${ATTN:-}" ] || ATTN=$($PY - <<'PY'
import importlib.util
import torch
print("sage" if importlib.util.find_spec("sageattention") and getattr(torch.version, "hip", None) is None else "sdpa")
PY
)
  # software rendering (no GPU EGL): render cameras once per step instead of continuously; same episodes, about 5x faster
  if [ "${LIBGL_ALWAYS_SOFTWARE:-}" = 1 ] && [[ " $RUN_ARGS " != *" --defer-camera-rendering "* ]]; then
    RUN_ARGS="$RUN_ARGS --defer-camera-rendering"
  fi
  echo "attention: $ATTN${RUN_ARGS:+   extra run options: $RUN_ARGS}"
}

draft_args() {  # options that select the drafter's weights
  local d=${DRAFT:-}
  [ -n "$d" ] || { [ -d "$OUT/distill/22m/checkpoint_best" ] && d=$OUT/distill/22m/checkpoint_best; } || true
  if [ -n "$d" ]; then echo "--cascade-draft-checkpoint $d"; fi
}

run() {  # run <name> <options...>: one resumable `python -m experiments run` into $OUT/<name>
  local name=$1; shift
  echo "-- $name"
  # shellcheck disable=SC2086  (RUN_ARGS is a list of options)
  envs/run_episode.sh --task obstacle_reach --models-dir "$MODELS" --attn "$ATTN" $RUN_ARGS "$@" \
    --output "$OUT/$name" --resume
}

planners() {  # planners <dir> <options...>: the report's four planners with the given episode options
  local dir=$1; shift
  local draft; draft=$(draft_args)
  [ -n "$draft" ] && echo "drafter: $draft" || echo "drafter: the released 22M (run \`./reproduce.sh distill\` or set DRAFT for a distilled one)"
  # shellcheck disable=SC2086  (draft is a list of options)
  {
    run "$dir/1b" --model-size 1b --samples 64 "$@"
    RJ_ROPE=keys run "$dir/1b_w8a8_rope" --model-size 1b --samples 64 --quant $W8A8 "$@"
    run "$dir/22m_1b" --model-size 1b --samples 64 --cascade-draft 22m --rescore 16 $draft "$@"
    RJ_ROPE=keys run "$dir/22m_1b_w8a8_rope" --model-size 1b --samples 64 --quant $W8A8 --cascade-draft 22m \
      --cascade-draft-quant fp16 --rescore 16 $draft "$@"
  }
}


stage_results() {
  say "Tables and figures from the result files in report/data/"
  local s=report/figures d=report/data f=$OUT/figures
  mkdir -p "$f"
  $PY -m experiments.studies.report_tables --out "$OUT/tables.md"
  export MPLBACKEND=Agg
  {
    $PY $s/n_sweep.py $d/n_sweep_outcomes.json $d/baseline_times_4090.json "$f/n_sweep"
    $PY $s/block_transforms.py "$f/block_transforms"
    $PY $s/w8a8_recipes.py "$f/w8a8_recipes" $d/w8a8_recipes_4090.json
    $PY $s/rope_fast_path.py $d/rope_4090.json "$f/rope_fast_path"
    $PY $s/released_drafter.py $d/short_horizon_outcomes.json $d/long_horizon_outcomes.json "$f/released_drafter"
    $PY $s/distilled_drafters.py $d/long_horizon_outcomes.json "$f/distilled_drafters"
    $PY $s/equal_time.py $d/short_horizon_outcomes.json $d/baseline_times_4090.json $d/planner_times_4090.json "$f/equal_time"
  } > "$OUT/figures.log" 2>&1 || { cat "$OUT/figures.log"; echo "a figure script failed" >&2; exit 1; }
  echo; echo "wrote $OUT/tables.md and $(find "$f" -name '*.pdf' | wc -l) figures (PDF and PNG) in $f/"
}

stage_setup() {
  say "Environment"
  $PY - <<'PY'
import importlib
import torch
print(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none found'}")
missing = [m for m in ("robocasa", "robosuite", "mujoco", "matplotlib") if importlib.util.find_spec(m) is None]
if missing:
    raise SystemExit(f"missing packages: {', '.join(missing)} (README.md, 'Install')")
PY
  say "Checkpoints (22M, 1B and the shared encoder, about 35 GB) in $MODELS/"
  if [ -e "$MODELS/wm-scaling-1b-norms/encoder.pth.tar" ] && [ -e "$MODELS/wm-scaling-22m-norms/encoder.pth.tar" ]; then
    echo "already there"
  else
    bash envs/fetch_models.sh 22m 1b
  fi
}

stage_smoke() {
  attention
  say "Smoke test: the 1B alone and the combined planner on the episode the report's planning times use (seed 10)"
  local draft; draft=$(draft_args)
  # shellcheck disable=SC2086
  {
    run smoke/1b --model-size 1b --samples 64 --obstacle-class CoffeeMachine --seed 10 --trials 1
    RJ_ROPE=keys run smoke/22m_1b_w8a8_rope --model-size 1b --samples 64 --quant $W8A8 --cascade-draft 22m \
      --cascade-draft-quant fp16 --rescore 16 $draft --obstacle-class CoffeeMachine --seed 10 --trials 1
  }
  # one episode: keep the per-planner columns, drop the paired comparison
  $PY -m experiments.studies.compare "1B alone=$OUT/smoke/1b" "Combined planner=$OUT/smoke/22m_1b_w8a8_rope" \
    | awk -F'|' 'BEGIN { OFS = "|" } { NF = 10; print $0 "|" }' | tee "$OUT/smoke/compare.md"
  echo; echo "One episode each: this checks the pipeline, it is not a measurement. The 8-bit planner's time includes the"
  echo "one-off compilation of its int8 kernels; \`./reproduce.sh episodes\` gives times and outcomes over many episodes."
}

stage_bench() {
  attention
  local shape="--models-dir $MODELS --batch-size 16 --ctx-frames 2 --horizon 2" s="" holdout=""
  [ "$ATTN" = sage ] && s=+sage
  [ -n "${HOLDOUT:-}" ] && holdout="--holdout --holdout-data $HOLDOUT --n-clips 128"
  mkdir -p "$OUT/bench"
  say "Time per 1B call: fp16 and the five W8A8 recipes${s:+ (with SageAttention)}"
  # shellcheck disable=SC2086
  $PY -m experiments bench --model-size 1b $shape $holdout --out "$OUT/bench/w8a8_1b.json" --variants fp16 ${s:+fp16$s} \
    w8a8_fused$s w8a8_smooth$s w8a8_smoothboth$s quarot_w8a8_fused_offline$s quarot_w8a8_fused$s
  say "RoPE fast path: time per call at each level (off = the released code)"
  for size in 1b 22m; do
    for mode in off tables fused keys; do
      echo -n "$size RJ_ROPE=$mode  "
      # shellcheck disable=SC2086
      RJ_ROPE=$mode $PY -m experiments bench --model-size $size $shape --variants fp16 \
        --out "$OUT/bench/rope_${size}_$mode.json" 2>&1 | grep -E "^\| fp16|[Ee]rror" || true
    done
  done
  echo; echo "wrote $OUT/bench/"
}

stage_distill() {
  attention
  local n=${DISTILL_EPISODES:-35} v=${DISTILL_VAL:-5} steps=${DISTILL_STEPS:-4000}
  say "Planning queries of the 1B alone (N = 256): $n training and $v validation episodes per obstacle"
  for obs in $OBSTACLES; do
    run "ctx/train_$obs" --model-size 1b --samples 256 --save-contexts --obstacle-class "$obs" --seed 100 --trials "$n"
    run "ctx/val_$obs" --model-size 1b --samples 256 --save-contexts --obstacle-class "$obs" --seed $((100 + n)) --trials "$v"
  done
  say "Distilling the 22M drafter ($steps steps, the 1B teacher in the loop)"
  if [ -e "$OUT/distill/22m/done.json" ]; then
    echo "already trained: $OUT/distill/22m"
  else
    # shellcheck disable=SC2086
    $PY -m experiments.distill train --models-dir "$MODELS" --data "$OUT"/ctx/train_* --val "$OUT"/ctx/val_* \
      --steps "$steps" --out "$OUT/distill/22m" ${DISTILL_ARGS:-}
  fi
  echo; echo "drafter: $OUT/distill/22m/checkpoint_best (the later stages pick it up)"
}

stage_episodes() {
  attention
  for obs in $OBSTACLES; do
    if [ "${FULL:-0}" = 1 ]; then
      say "Short horizon, $obs: seeds 10-49 and a second planner-noise replicate of seeds 10-19"
      planners "episodes/$obs" --obstacle-class "$obs" --seed 10 --trials 40
      planners "episodes/${obs}_replicate" --obstacle-class "$obs" --seed 10 --trials 10 --planner-seed-offset 1000
    else
      say "Short horizon, $obs: ${EPISODES:-10} episodes from seed 10"
      planners "episodes/$obs" --obstacle-class "$obs" --seed 10 --trials "${EPISODES:-10}"
    fi
  done
}

long_draft() {  # the distilled long-horizon drafter's checkpoint directory, if there is one
  local d=${LONG_DRAFT:-}
  [ -n "$d" ] || { [ -d "$OUT/distill_long/22m/checkpoint_best" ] && d=$OUT/distill_long/22m/checkpoint_best; } || true
  echo "$d"
}

stage_distill_long() {
  attention
  local n=${LONG_DISTILL_EPISODES:-55} v=${LONG_DISTILL_VAL:-10} steps=${LONG_DISTILL_STEPS:-2000}
  say "Long horizon: planning queries of the 1B alone, $n training and $v validation episodes"
  # shellcheck disable=SC2086  (LONG is a list of options)
  {
    run ctx_long/train --model-size 1b $LONG --save-contexts --seed 100 --trials "$n"
    run ctx_long/val --model-size 1b $LONG --save-contexts --seed $((100 + n + 5)) --trials "$v"
  }
  say "Distilling the long-horizon 22M drafter ($steps steps, the 1B teacher in the loop)"
  if [ -e "$OUT/distill_long/22m/done.json" ]; then
    echo "already trained: $OUT/distill_long/22m"
  else
    # shellcheck disable=SC2086
    $PY -m experiments.distill train --models-dir "$MODELS" --data "$OUT/ctx_long/train" --val "$OUT/ctx_long/val" \
      --steps "$steps" --batch 32 --lr 2e-4 --eval-samples 128 --eval-rescore 32 --eval-elites 4 --eval-every 250 \
      --out "$OUT/distill_long/22m" ${DISTILL_ARGS:-}
  fi
  echo; echo "drafter: $OUT/distill_long/22m/checkpoint_best (\`./reproduce.sh long\` picks it up)"
}

stage_long() {
  attention
  local n=${LONG_EPISODES:-5} d; d=$(long_draft)
  say "Long horizon: $n episodes from seed 0"
  # shellcheck disable=SC2086  (LONG is a list of options)
  {
    run long/1b --model-size 1b $LONG --seed 0 --trials "$n"
    run long/22m --model-size 22m $LONG --seed 0 --trials "$n"
    run long/22m_1b --model-size 1b $LONG --cascade-draft 22m --rescore 32 --seed 0 --trials "$n"
  }
  local arms=("1B alone=$OUT/long/1b" "Released 22M alone=$OUT/long/22m" "Released 22M + 1B=$OUT/long/22m_1b")
  if [ -n "$d" ]; then
    echo "distilled drafter: $d"
    d=$(cd "$d" && pwd)
    ln -sfn "$(cd "$MODELS" && pwd)/vjepa2_1_vitG_384.pt" "$d/encoder.pth.tar"   # so that it also loads as a planner on its own
    # shellcheck disable=SC2086
    {
      run long/22m_distilled --model-size 22m --checkpoint-dir "$d" $LONG --seed 0 --trials "$n"
      run long/22m_distilled_1b --model-size 1b $LONG --cascade-draft 22m --cascade-draft-checkpoint "$d" --rescore 32 \
        --seed 0 --trials "$n"
    }
    arms+=("Distilled 22M alone=$OUT/long/22m_distilled" "Distilled 22M + 1B=$OUT/long/22m_distilled_1b")
  else
    echo "no distilled long-horizon drafter (run \`./reproduce.sh distill-long\` or set LONG_DRAFT): released 22M only"
  fi
  say "The long-horizon planners on the same episodes"
  $PY -m experiments.studies.compare --json "$OUT/long/compare.json" "${arms[@]}" | tee "$OUT/long/compare.md"
}

stage_compare() {
  say "The four planners on the same episodes"
  # outputs/reproduce/episodes/<obstacle>/<planner>: regroup as <planner> over the obstacles
  $PY -m experiments.studies.compare --json "$OUT/episodes/compare.json" \
    "1B alone=$OUT/episodes/*/1b" "Cheaper calls: W8A8 1B, RoPE fast path=$OUT/episodes/*/1b_w8a8_rope" \
    "Fewer calls: 22M drafter + 1B=$OUT/episodes/*/22m_1b" "Both=$OUT/episodes/*/22m_1b_w8a8_rope" \
    | tee "$OUT/episodes/compare.md"
}

case ${1:-results} in
  results) stage_results ;;
  setup) stage_setup ;;
  smoke) stage_setup; stage_smoke ;;
  bench) stage_bench ;;
  distill) stage_distill ;;
  episodes) stage_episodes; stage_compare ;;
  distill-long) stage_distill_long ;;
  long) stage_long ;;
  all) stage_setup; stage_bench; stage_distill; stage_episodes; stage_compare; stage_distill_long; stage_long; stage_results ;;
  -h|--help|help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown stage: $1 (try ./reproduce.sh help)" >&2; exit 2 ;;
esac
