# Distilling 1B into the 22M draft: plan (handoff 4.7)

Written 2026-12-02 before any training run, on the MI325X. The recipient approved the outline in conversation
(train on the three benchmark obstacles with seeds outside 10–19, add a leave-one-obstacle-out run, launch the
full run if the smoke run passes) and delegated the remaining choices; those are marked "my call".

## 1. Objective

The draft's job in the cascade is to put 1B's elites inside its own top M. The measure the training is meant to
move is **elite recall**: within one CEM iteration's N candidates, the share of 1B's k best that are among the
draft's M best (M = N/4, k = the cascade's elite count for M). Spearman correlation and whether 1B's single best
is kept are reported beside it.

Losses (code: `experiments/distill.py`), per group of candidates from one CEM iteration:

- **feature**: L1 between the student's and 1B's predicted frames over the rollout, both views.
- **score**: L1 between the student's per-step rewards and 1B's.
- **rank**: KL between softmax(return / (tau · std of 1B's returns)) of 1B and of the student, tau = 0.5, so the
  weight sits on 1B's best candidates.

## 2. Data

- **Source**: the planner's own queries. `run --save-contexts` saves, for every planning decision of a 1B-alone
  episode at N = 256, the context (warm-up step and current frame, both cameras), the goal features, and each CEM
  iteration's 256 candidates with 1B's rewards. 18 iterations and 4,608 candidates per episode.
- **Training**: seeds 100–134 on CoffeeMachine, Toaster and Accessory (105 episodes, about 1,900 groups and
  480,000 candidates).
- **Validation** (chooses the variant and the checkpoint): seeds 135–139 on the three obstacles (15 episodes).
- **Held out** (reported once per chosen checkpoint): seeds 10–19 on the three obstacles, the benchmark's seeds.
  Never trained on, never used to choose anything.
- **Labels**: 1B's rewards are saved with the data. For the feature loss 1B's predicted frames are computed inside
  the training loop (fp16, KV-cached, the planner's arithmetic); they are too large to store.
- **Leave-one-obstacle-out**: three more runs, each trained on two obstacles and tested on the third, to say
  whether the gain is specific to scenes seen in training.

## 3. Training on ROCm

- Not the upstream trainer (written for 16 nodes and a data mixture that is not here). A single-GPU loop,
  `python -m experiments.distill train`, around the planner's inference code.
- Student: the released 22M weights, all parameters trained, fp16 autocast with gradient scaling over fp32
  weights (the planner's inference precision). An fp32 forward was the first choice and is not possible here: on
  ROCm the fused attention kernels refuse fp32 inputs with a mask ("No available kernel", found by `distill check`
  before any training). AdamW, weight decay 0.01, gradient clip 1.0, 100 warm-up steps,
  linear decay to 10%.
- The student is trained through full forwards over the short history (context frames, then its own predictions).
  `distill check` measures that this is the same function as the planner's KV-cached rollout, and that the saved
  context reproduces 1B's saved rewards. Training does not start unless both hold.
- One step = one group, 64 of its candidates.

## 4. Budget and stopping

- Each run: 4,000 steps, one GPU, at most 3 GPU hours; eight runs at once on one node's worth of GPUs.
- Checkpoint and validation every 500 steps. A run stops on a non-finite loss or gradient. Otherwise it runs to
  the end, and the checkpoint with the best validation elite recall is kept.

## 5. Evaluation and decision rules (fixed here)

Both steps compare with the **released 22M**.

1. **Ranking** on the held-out seeds, at N = N\* and M = N\*/4 (N\* from experiment 1): the distilled draft
   *improves* ranking if its elite recall, averaged per episode, is higher and the 95% bootstrap interval of the
   paired per-episode difference excludes zero. Reported per obstacle and pooled, with Spearman and best-kept, and
   with the released 50M, 100M and 300M as reference rows.
2. **Cascade** (experiment 4.4 with the distilled draft, 30 episodes, paired): the handoff's rule. It *keeps*
   1B's outcome if it reaches at most one seed in ten fewer and the 95% interval of the paired mean difference in
   final distance includes zero or lies on the closer side; it *loses* it with three or more fewer or an interval
   wholly on the further side.

Step 2 is run for the chosen checkpoint whether or not step 1 passes (my call: it is cheap here), and both
outcomes are reported. The variant is chosen on the validation seeds only.

## 6. Smoke run

300 steps with the feature and rank losses on whatever training data has been generated, validation at steps 0,
150 and 300. It passes if (a) the mean training loss of the last 50 steps is below that of the first 50, (b)
validation elite recall at step 300 is not more than 0.02 below step 0, and (c) the checkpoint loads into a
one-episode cascade run (`--cascade-draft 22m --cascade-draft-checkpoint <dir>`) that completes. The recipient
agreed that the full runs launch if it passes.

## 7. Runs

| run | data | losses | learning rate |
|---|---|---|---|
| feat | 3 obstacles | feature | 5e-5 |
| feat_rank | 3 obstacles | feature + rank | 5e-5 |
| feat_rank_hi | 3 obstacles | feature + rank | 2e-4 |
| score_rank | 3 obstacles | score + rank (no 1B in the loop) | 5e-5 |
| loo_CoffeeMachine, loo_Toaster, loo_Accessory | the other two obstacles | feature + rank | 5e-5 |
| feat_rank_100m | 3 obstacles, 100M student | feature + rank | 5e-5 |

The loss weights are set from the magnitudes the smoke run shows, before the full runs, and recorded in each
run's `config.json`.

## 8. Outputs

`outputs/distill/<run>/`: `config.json` (every option, data sizes), `log.jsonl` (training and validation rows),
`checkpoint/` and `checkpoint_best/` (`config.json`, `world_model.pth.tar`: loadable by the cascade),
`best.json`, `done.json`. Data: `outputs/ctx/`. Ranking tables: `outputs/distill/agree_*.json`. The code runs
from snapshots under `~/robo_jepa_snap/` that record the commit and the uncommitted diff.

## 9. Changes after the plan was written

- **Before training.** Student precision changed from fp32 to fp16 autocast (section 3): the fp32 path does not run
  on ROCm.
- **06:05 UTC, from the validation seeds at step 500.** Feature loss alone raised validation elite recall from
  0.902 to 0.987; adding the rank loss at weight 0.1 lowered it to 0.736 (learning rate 5e-5) and 0.651 (2e-4),
  and score + rank without 1B in the loop to 0.569. The rank term's gradient is about five times the feature
  term's and is clipped with it. The three leave-one-obstacle-out runs and the 100M run had just started with
  feature + rank; they were cancelled (kept as `outputs/distill/cancelled_*`) and the leave-one-out runs
  relaunched with the feature loss alone. The 100M student was dropped (the released 100M already keeps 0.993 of
  1B's elites) and its GPU given to `feat_hi` (feature loss, learning rate 2e-4). `feat_rank`, `feat_rank_hi`
  and `score_rank` run to the end as planned.

## 10. Extension: a setting where the released drafts fail (written 09:50 UTC, before any distilled result there)

On the handoff's benchmark the released 50M alone keeps 1B's outcome, so the benchmark cannot show whether
distillation matters where 1B is needed. A harder setting does: Toaster, horizon 5, 12 planning steps, CEM 5 then 3
iterations, N = 128, legacy preset (`envs/hard_arms.sh` has the full command). There, on seeds 0–29, 1B alone at
N = 128 reaches 18 of 30 (7.9 cm); 1B at N = 32, both released cascades (128 → 32) and the released 22M and 50M
alone all lose by the handoff's rule, and the released 22M keeps 0.73 of 1B's elites (the benchmark-distilled draft
0.80, the released 300M 0.96).

- **Data**: 1B-alone episodes at N = 128 with `--save-contexts`: seeds 100–154 for training (55 episodes), 160–169
  for validation, 0–24 held out for ranking (the first 300 groups); seeds 0–29 for outcomes.
- **Runs** (22M student, feature loss unless noted): `hfeat` (batch 32, 2,000 steps), `hfeat_hi` (learning rate
  2e-4), `hfeat_init` (starting from the benchmark-distilled draft), `hfeat_b16` (batch 16), `hscore` and
  `hscore_rank` (no 1B in the loop, batch 32, 3,000 steps). Two no-teacher runs at batch 64 were cancelled 15
  minutes in because they would have outlasted their 6-hour limit (a 10-step rollout costs about 6 s per step).
- **Choice**: the run with the highest validation elite recall at its best checkpoint (N = 128, M = 32, k = 4),
  ties broken by Spearman. Because the batch-16 run finishes about 100 minutes before the others, its arms are
  launched when it finishes as a preview; the chosen run is still decided on validation.
- **Rules**: ranking improves if the per-episode gain in elites kept over the released 22M has a 95% interval above
  zero (held-out seeds 0–24). Outcome: the handoff's keep / lose rule on 30 episodes against 1B alone at N = 128,
  for the distilled cascade (128 → 32) and the distilled draft alone at N = 128; the released cascade and the
  released 22M alone are the rows to beat.
- **10:00 UTC, change to the preview**: the hard-setting runs slowed to about 5 s per step (shared nodes), so the
  preview arms use the feature run's checkpoint at step 500 (`hfeat_s500`, validation elite recall 0.921 against
  0.664 released) instead of waiting for the batch-16 run. Decided before any outcome with a distilled draft in
  this setting was seen.
- **10:22 UTC, more outcome seeds**: after the preview (step-500 draft: cascade 22/30 reached, alone 16/30, both
  "keep" against 1B alone at 18/30, with wide intervals) the references are also being run on seeds 30–59, and 1B
  alone at N = 48 (the cascade's planning time) on seeds 0–59. The final draft is evaluated on all 60; the table
  for seeds 0–29 is reported separately, as fixed above.
- **12:20 UTC, the choice**: best validation elite recall per run: `hfeat_hi` 0.993, `hfeat`, `hfeat_init` and
  `hfeat_b16` 0.987 (one elite of 304 apart), `hscore_rank` 0.941, `hscore` 0.842. By the rule the chosen run is
  `hfeat_hi`. `hfeat_b16` had finished 70 minutes earlier and was evaluated first as the preview; both are
  reported, and `hfeat_hi`'s rows are the ones the rule selects.
