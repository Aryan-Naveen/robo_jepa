#!/bin/bash
# Regenerate every table of this report from the result files under outputs/ (run from the repo root after
# `source envs/amd_env.sh`). Nothing here is typed in by hand.
set -euo pipefail
T=reports/mi325x_20261202/tables; mkdir -p $T
P=$(mktemp -d outputs/pool.XXXXXX)   # fresh symlink directory per run (old ones can be deleted)
cmp() { python -m experiments.studies.compare "$@"; }
# pooled run directories: benchmark seeds (two planner-noise replicates) plus extension seeds 20-49
pool() { a=$1; n=$2; shift 2; i=0; for o in CoffeeMachine Toaster Accessory; do for d in "$@"; do
  for r in $(eval echo $d); do [ -d "$r" ] && { i=$((i+1)); ln -sfn "$(realpath "$r")" $P/${a}__${o}__${n}__$i; }; done; done; done; }

python -m experiments.studies.nstar outputs/e1 outputs/e1r --json $T/e1_nstar.json > $T/e1_nstar.md
python experiments/studies/module_profile.py outputs/e2/1b/n* > $T/e2_profile.md
{ echo "Every N of experiment 1, coffee machine, both replicates:"; echo
  python experiments/studies/module_profile.py outputs/e1/1b_CoffeeMachine/n*; } > $T/e2_profile_all_n.md
for N in n0064 n0016; do
  cmp --json $T/e4_$N.json "1B alone=outputs/e1*/1b_*/$N" "22M + 1B=outputs/e4*/22m_1b_*/$N" \
    "50M + 1B=outputs/e4*/50m_1b_*/$N" "100M + 1B=outputs/e4*/100m_1b_*/$N" "22M alone=outputs/e4*/22m_[CTA]*/$N" \
    "50M alone=outputs/e4*/50m_[CTA]*/$N" "100M alone=outputs/e4*/100m_[CTA]*/$N" \
    "distilled 22M + 1B=outputs/d4*/feat_1b_*/$N" "distilled 22M alone=outputs/d4*/feat_[CTA]*/$N" \
    "distilled 22M (no 1B in training loop) + 1B=outputs/d4*/score_rank_1b_*/$N" \
    "distilled 22M (no 1B in training loop) alone=outputs/d4*/score_rank_[CTA]*/$N" > $T/e4_$N.md
  cmp --json $T/e5_$N.json "1B alone=outputs/e1*/1b_*/$N" "int8 1B alone=outputs/e5*/1bint8_*/$N" \
    "22M + int8 1B=outputs/e5*/22m_1bint8_*/$N" "50M + int8 1B=outputs/e5*/50m_1bint8_*/$N" \
    "100M + int8 1B=outputs/e5*/100m_1bint8_*/$N" "distilled 22M + int8 1B=outputs/d5*/feat_1bint8_*/$N" \
    "22M + 1B (fp16)=outputs/e4*/22m_1b_*/$N" > $T/e5_$N.md
done
cmp --json $T/e4_n0256_alone.json "1B alone=outputs/e1*/1b_*/n0256" "22M alone=outputs/e4*/22m_[CTA]*/n0256" \
  "50M alone=outputs/e4*/50m_[CTA]*/n0256" "100M alone=outputs/e4*/100m_[CTA]*/n0256" > $T/e4_n0256_alone.md
cmp --json $T/x_n0064.json "1B alone=outputs/x/1b_*/s*/n0064" "22M + 1B=outputs/x/22m_1b_*/s*/n0064" \
  "50M + 1B=outputs/x/50m_1b_*/s*/n0064" "22M alone=outputs/x/22m_[CTA]*/s*/n0064" \
  "50M alone=outputs/x/50m_[CTA]*/s*/n0064" "distilled 22M + 1B=outputs/dx/feat_1b_*/s*/n0064" \
  "distilled 22M alone=outputs/dx/feat_[CTA]*/s*/n0064" \
  "distilled 22M (no 1B in training loop) + 1B=outputs/dx/score_rank_1b_*/s*/n0064" \
  "distilled 22M (no 1B in training loop) alone=outputs/dx/score_rank_[CTA]*/s*/n0064" \
  "1B alone at N = 20=outputs/x/1b_*/s*/n0020" > $T/x_n0064.md
pool 1b n0064 'outputs/e1/1b_$o/n0064' 'outputs/e1r/1b_$o/n0064' 'outputs/x/1b_$o/s*/n0064'
pool 1b n0020 'outputs/e1/1b_$o/n0020' 'outputs/e1r/1b_$o/n0020' 'outputs/x/1b_$o/s*/n0020'
for a in 22m_1b 50m_1b 22m 50m; do pool $a n0064 "outputs/e4/${a}_\$o/n0064" "outputs/e4r/${a}_\$o/n0064" "outputs/x/${a}_\$o/s*/n0064"; done
for v in feat score_rank; do for a in ${v}_1b $v; do pool $a n0064 "outputs/d4/${a}_\$o/n0064" "outputs/d4r/${a}_\$o/n0064" "outputs/dx/${a}_\$o/s*/n0064"; done; done
cmp --json $T/pooled_n0064.json "1B alone=$P/1b__*__n0064__*" "22M + 1B=$P/22m_1b__*__n0064__*" \
  "50M + 1B=$P/50m_1b__*__n0064__*" "22M alone=$P/22m__*__n0064__*" \
  "50M alone=$P/50m__*__n0064__*" "distilled 22M + 1B=$P/feat_1b__*__n0064__*" \
  "distilled 22M alone=$P/feat__*__n0064__*" \
  "distilled 22M (no 1B in training loop) + 1B=$P/score_rank_1b__*__n0064__*" \
  "distilled 22M (no 1B in training loop) alone=$P/score_rank__*__n0064__*" \
  "1B alone at N = 20=$P/1b__*__n0020__*" > $T/pooled_n0064.md
# the draft distilled on the hard setting (plan section 10), run on the benchmark
HR=${HARD_RUN:-hfeat_hi}; HR2=hfeat_b16   # the rule-chosen hard-setting draft, and the one evaluated first
for a in ${HR}_1b $HR ${HR2}_1b $HR2; do pool $a n0064 "outputs/d4/${a}_\$o/n0064" "outputs/d4r/${a}_\$o/n0064" "outputs/dx/${a}_\$o/s*/n0064"; done
cmp --json $T/pooled_n0064_harddraft.json "1B alone=$P/1b__*__n0064__*" "22M alone=$P/22m__*__n0064__*" \
  "22M distilled on the benchmark, alone=$P/feat__*__n0064__*" \
  "22M distilled on the hard setting, alone=$P/${HR}__*__n0064__*" \
  "22M distilled on the hard setting + 1B=$P/${HR}_1b__*__n0064__*" \
  "22M distilled on the hard setting (batch-16 run), alone=$P/${HR2}__*__n0064__*" \
  "22M distilled on the hard setting (batch-16 run) + 1B=$P/${HR2}_1b__*__n0064__*" > $T/pooled_n0064_harddraft.md
python -m experiments.studies.iso --alone "outputs/e1*/1b_*" --cascade "outputs/e4*/22m_1b_*/n0064" > $T/e6_iso_n0064.json
python -m experiments.studies.iso --alone "outputs/e1*/1b_*" --cascade "outputs/e4*/22m_1b_*/n0016" > $T/e6_iso_n0016.json
cmp --json $T/e6_n0064.json "22M + 1B at N = 64=outputs/e4*/22m_1b_*/n0064" "1B alone at N = 20=outputs/e1*/1b_*/n0020" > $T/e6_n0064.md
cmp --json $T/e6_n0064_pooled.json "22M + 1B at N = 64=$P/22m_1b__*__n0064__*" \
  "1B alone at N = 20=$P/1b__*__n0020__*" "50M alone at N = 64=$P/50m__*__n0064__*" \
  "distilled 22M alone at N = 64=$P/feat__*__n0064__*" > $T/e6_n0064_pooled.md
cmp --json $T/e6_n0016.json "22M + 1B at N = 16=outputs/e4*/22m_1b_*/n0016" "1B alone at N = 9=outputs/e6*/1b_*/n0009" > $T/e6_n0016.md
D=outputs/distill
python -m experiments.distill compare $D/agree_heldout_released_22m.json $D/agree_heldout_feat.json \
  $D/agree_heldout_score_rank.json $D/agree_heldout_released_50m.json $D/agree_heldout_released_100m.json \
  $D/agree_heldout_released_300m.json > $T/distill_agreement_heldout.md
for o in CoffeeMachine Toaster Accessory; do [ -e $D/agree_loo_$o.json ] && python -m experiments.distill compare $D/agree_loo_$o.json > $T/distill_agreement_loo_$o.md; done
# leave-one-obstacle-out drafts planning alone on the obstacle they never saw (N = 64, benchmark + extension seeds)
for O in CoffeeMachine Toaster Accessory; do i=0
  for a in 1b 22m; do for d in outputs/e1/${a}_$O/n0064 outputs/e1r/${a}_$O/n0064 outputs/e4/${a}_$O/n0064 outputs/e4r/${a}_$O/n0064 outputs/x/${a}_$O/s*/n0064; do
    [ -d $d ] && { i=$((i+1)); ln -sfn $(realpath $d) $P/loo-${a}__${O}__$i; }; done; done
  for a in loo_$O feat; do b=$a; [ $a = loo_$O ] && b=loo
    for d in outputs/d4/${a}_$O/n0064 outputs/d4r/${a}_$O/n0064 outputs/dx/${a}_$O/s*/n0064; do
      [ -d $d ] && { i=$((i+1)); ln -sfn $(realpath $d) $P/loo-${b}__${O}__$i; }; done
    for d in outputs/d4/${a}_1b_$O/n0064 outputs/d4r/${a}_1b_$O/n0064 outputs/dx/${a}_1b_$O/s*/n0064; do
      [ -d $d ] && { i=$((i+1)); ln -sfn $(realpath $d) $P/loo-${b}c__${O}__$i; }; done
  done
done
cmp --json $T/distill_loo_n0064.json "1B alone=$P/loo-1b__*" "released 22M alone=$P/loo-22m__*" \
  "22M distilled without this obstacle, alone=$P/loo-loo__*" "22M distilled on all three, alone=$P/loo-feat__*" \
  "22M distilled without this obstacle + 1B=$P/loo-looc__*" > $T/distill_loo_n0064.md
for r in feat feat_rank feat_rank_hi feat_hi score_rank loo_CoffeeMachine loo_Toaster loo_Accessory; do
  python - $r <<'PY2'
import json, sys
r = sys.argv[1]
rows = [json.loads(l) for l in open(f"outputs/distill/{r}/log.jsonl")]
ev = [x for x in rows if "eval" in x]
print(f"| {r} | " + " | ".join(f"{x['eval']['spearman']:.3f} / {x['eval']['elite_recall']:.3f}" for x in ev) + " |")
PY2
done > $T/distill_validation_curves.md
# the same arms with RJ_ROPE=fused (bit-identical predictions; see rope/): planning time only
cmp --json $T/rope_n0064.json "1B alone=outputs/e1/1b_*/n0064" "1B alone, RoPE fused=outputs/rope4/1b_*/n0064" \
  "22M + 1B=outputs/e4/22m_1b_*/n0064" "22M + 1B, RoPE fused=outputs/rope4/22m_1b_*/n0064" \
  "50M alone=outputs/e4/50m_*/n0064" "50M alone, RoPE fused=outputs/rope4/50m_*/n0064" \
  "distilled 22M alone=outputs/d4/feat_[CTA]*/n0064" "distilled 22M alone, RoPE fused=outputs/rope4/feat_*/n0064" > $T/rope_n0064.md
cmp --json $T/rope_n0016.json "1B alone=outputs/e1/1b_*/n0016" "1B alone, RoPE fused=outputs/rope4/1b_*/n0016" \
  "22M + 1B=outputs/e4/22m_1b_*/n0016" "22M + 1B, RoPE fused=outputs/rope4/22m_1b_*/n0016" > $T/rope_n0016.md
cmp --json $T/rope_n0256.json "1B alone=outputs/e1/1b_*/n0256" "1B alone, RoPE fused=outputs/rope4/1b_*/n0256" > $T/rope_n0256.md
# hard setting (reports/distill_20261202/plan.md section 10): seeds 0-29 as fixed there, then all 60
[ -d outputs/hard/${HR}_n0128 ] && {
cmp --json $T/hard_n30.json "1B alone, N = 128=outputs/hard/1b_n0128_ctx/s*" "1B alone, N = 48=outputs/hard/1b_n0048/s*" \
  "1B alone, N = 32=outputs/hard/1b_n0032/s*" "22M + 1B=outputs/hard/22m_1b_n0128/s*" "50M + 1B=outputs/hard/50m_1b_n0128/s*" \
  "22M alone=outputs/hard/22m_n0128/s*" "50M alone=outputs/hard/50m_n0128/s*" \
  "distilled 22M + 1B=outputs/hard/${HR}_1b_n0128/s*" "distilled 22M alone=outputs/hard/${HR}_n0128/s*" \
  "distilled 22M (batch-16 run) + 1B=outputs/hard/${HR2}_1b_n0128/s*" "distilled 22M (batch-16 run) alone=outputs/hard/${HR2}_n0128/s*" > $T/hard_n30.md
cmp --json $T/hard_n60.json "1B alone, N = 128=outputs/hard*/1b_n0128*/s*" "1B alone, N = 48=outputs/hard*/1b_n0048/s*" \
  "22M + 1B=outputs/hard*/22m_1b_n0128/s*" "22M alone=outputs/hard*/22m_n0128/s*" \
  "distilled 22M + 1B=outputs/hard*/${HR}_1b_n0128/s*" "distilled 22M alone=outputs/hard*/${HR}_n0128/s*" \
  "distilled 22M (batch-16 run) + 1B=outputs/hard*/${HR2}_1b_n0128/s*" "distilled 22M (batch-16 run) alone=outputs/hard*/${HR2}_n0128/s*" \
  "distilled 22M (step 500 preview) + 1B=outputs/hard*/hfeat_s500_1b_n0128/s*" "distilled 22M (step 500 preview) alone=outputs/hard*/hfeat_s500_n0128/s*" > $T/hard_n60.md
cmp --json $T/hard_iso_n60.json "distilled 22M + 1B=outputs/hard*/${HR}_1b_n0128/s*" "1B alone, N = 48=outputs/hard*/1b_n0048/s*" \
  "22M + 1B=outputs/hard*/22m_1b_n0128/s*" > $T/hard_iso_n60.md
cmp --json $T/hard_alone_n60.json "22M alone=outputs/hard*/22m_n0128/s*" "distilled 22M alone=outputs/hard*/${HR}_n0128/s*" \
  "distilled 22M + 1B=outputs/hard*/${HR}_1b_n0128/s*" > $T/hard_alone_n60.md
cmp --json $T/hard_cascade_vs_alone_n60.json "distilled 22M alone=outputs/hard*/${HR}_n0128/s*" \
  "distilled 22M + 1B=outputs/hard*/${HR}_1b_n0128/s*" > $T/hard_cascade_vs_alone_n60.md
python -m experiments.distill compare outputs/distill/agree_hard_22m.json outputs/distill/agree_hard_22m_benchfeat.json \
  outputs/distill/agree_hard_h*.json outputs/distill/agree_hard_50m.json outputs/distill/agree_hard_100m.json \
  outputs/distill/agree_hard_300m.json > $T/hard_agreement.md
python -m experiments.distill compare outputs/distill/agree_heldout_released_22m.json outputs/distill/agree_heldout_feat.json \
  outputs/distill/agree_heldout_h*.json > $T/distill_agreement_cross.md
for r in hfeat hfeat_hi hfeat_init hfeat_b16 hscore_rank hscore; do
  python - $r <<'PY2'
import json, sys
r = sys.argv[1]
ev = [x for x in map(json.loads, open(f"outputs/distill/{r}/log.jsonl")) if "eval" in x]
print(f"| {r} | " + " | ".join(f"{x['step']}: {x['eval']['spearman']:.3f} / {x['eval']['elite_recall']:.3f}" for x in ev) + " |")
PY2
done > $T/hard_validation_curves.md
}
echo "tables written to $T"
