# MI325X results for the handoff's experiments (2026-12-02)

One AMD Instinct MI325X per job, torch 2.11.0+rocm7.1, branch `neehal/handoff-amd` (on main at
`5d8a359`). Every number below comes from a result file through `make_tables.sh`; the full tables are in
`tables/` and `e3/`. Setup differences from the NVIDIA machines are in `envs/README.md`.

## What we found

1. **The outcome curve flattens early.** By the pre-registered rule N\* = 16. The reached count keeps rising until
   N = 64 (29 of 60 at N = 16, 43 of 60 at N = 64 and at N = 256), so experiments 4 to 6 were run at both 16 and 64.
2. **The predictor is the cost.** Encoder calls are 20 per episode at every N; predictor calls are 41, 41, 143 and
   551 at N = 2, 16, 64, 256, matching the handoff's check values.
3. **On the benchmark the cascade keeps 1B's outcome at less than half the planning time**, and beats 1B alone at
   equal planning time. At N = 64 the 22M + 1B cascade reaches 109 of 150 episodes against 112 for 1B alone, in
   0.92 s per decision against 2.20 s. 1B alone at N = 20 (0.93 s) reaches 86 of 150 and ends 1.5 cm further (95%
   interval 0.0 to 2.9). At N\* = 16, against 1B at N = 9: 31 against 15 of 60 reached, 3.2 cm closer (0.7 to 5.8).
4. **But the benchmark does not show that 1B is needed.** The released 50M alone keeps 1B's outcome at N = 64 in
   0.48 s per decision (109 of 150 reached); it keeps 99.4% of 1B's elites. Only the released 22M alone reaches
   fewer (90 of 150).
5. **A harder setting does need 1B, and there the released drafts fail.** With ten-step rollouts on the toaster,
   1B alone reaches 33 of 60; the released 22M reaches 22 alone and 19 in the cascade, which is worse than 1B
   re-scoring its own random candidates.
6. **A 22M distilled from 1B keeps 1B's outcome in both settings.** Distilled on the harder setting it reaches 36
   of 60 there alone, at an eighth of 1B's planning time (3.7 against 31.9 s per decision), and 29 of 60 in the
   cascade; two other distilled drafts reach 29 to 43 alone and 35 to 41 in the cascade, so the drafts vary and
   none is shown to beat 1B. The same draft alone on the benchmark reaches 106 of 150 against 1B's 112, at 0.39
   against 2.20 s. A draft distilled on the benchmark matches 1B there (114 of 150 at 0.36 s) but does not carry
   over to the harder setting.
7. **Quantization does not speed up 1B on this machine.** int8 linear layers run at the speed of fp16 (116 against
   118 ms per call at batch 16) and each planner process pays about 40 s of compilation, so the int8 cascade is
   slower than the fp16 one (1.41 against 0.90 s per decision at N = 64). The outcome is kept. SageAttention does
   not run on ROCm and FA3 FP8 cannot.
8. **The largest cost inside a 1B call is RoPE, not the linear layers.** It is 30% of a step at batch 16 and 58%
   at batch 1; all linear layers together are 10 to 36%.
9. **Caching the RoPE tables removes about 30% of the planning time of every planner, with bit-identical
   predictions.** A prototype (`RJ_ROPE=fused`, off by default) gives the same distance at every step of 210
   episodes; 1B alone at N = 64 goes from 2.24 to 1.58 s per decision, the 22M + 1B cascade from 0.91 to 0.62 s.

## Status against the handoff

| # | experiment | state on the MI325X |
|---|---|---|
| 1 | Sample-size sweep and N\* | done: 14 sizes × 3 obstacles × seeds 10–19 × 2 planner-noise replicates (840 episodes) |
| 2 | Runtime profile | done; counts match the handoff's check |
| 3 | Quantization of 1B | done for everything that can run here; W8A4 and QuaRot are simulated arithmetic; no SageAttention or FA3 FP8 kernel exists on this machine |
| 4 | Cascade at N\* | done at N = 16 and N = 64, released 22M, 50M, 100M and the distilled 22M, with each draft alone as an added row |
| 5 | Cascade with quantized 1B | done with SmoothQuant W8A8 on 1B and an fp16 draft |
| 6 | Iso-latency | done for both sample sizes |
| 4.7 | Distillation | done: plan in `reports/distill_20261202/plan.md`, eight runs on the benchmark's problems, ranking and outcome evaluation, leave-one-obstacle-out |
| + | Beyond the handoff | a harder setting with six distillation runs of its own; a RoPE fast path; seeds 20–49 on the benchmark |

Not on N = 1 (dropped: CEM needs two candidates). Each outcome arm has 60 episodes on the benchmark seeds (two
replicates of the handoff's 30), and the main arms at N = 64 also have 90 episodes on seeds 20–49 that nothing was
tuned or trained on.

## Experiment 1: outcome against sample size (1B alone, 60 episodes per N)

| N | reached | mean final cm | median cm | planning s / decision |
|---|---|---|---|---|
| 2 | 0/60 | 29.7 | 30.4 | 0.44 |
| 4 | 8/60 | 17.7 | 14.8 | 0.43 |
| 8 | 13/60 | 13.5 | 7.8 | 0.49 |
| 16 | 29/60 | 9.7 | 5.3 | 0.66 |
| 20 | 35/60 | 9.3 | 4.6 | 0.92 |
| 24 | 37/60 | 8.6 | 3.7 | 1.03 |
| 32 | 35/60 | 8.4 | 4.2 | 1.15 |
| 64 | 43/60 | 8.4 | 3.2 | 2.18 |
| 128 | 42/60 | 8.4 | 3.6 | 4.30 |
| 256 | 43/60 | 7.6 | 2.9 | 8.19 |

- **The rule** (handoff decision 3, written into `experiments/studies/nstar.py` before the curve was read, with two
  additions: both replicates pooled, and every larger N must pass too): plateau 8.1 cm; N = 16 is the smallest N
  within 2 cm whose paired interval to N = 256 includes zero (+2.1 cm, −0.3 to +4.6). **N\* = 16.**
- **Why N = 64 as well.** At N = 16 the cascade re-scores 4 candidates and keeps 2 elites. Applying the handoff's
  own "keeps the outcome" rule (section 7) to the sweep, N = 64 is the smallest N that keeps N = 256's outcome with
  every larger N keeping it too. This second operating point was chosen after the sweep and before any cascade ran.
- **Per obstacle** (`tables/e1_nstar.md`): the toaster stays at 13 to 17 cm at every N ≥ 10; the coffee machine
  and the paper towel holder flatten at N = 32 to 64.
- Up to N = 16 the candidates are one batch, and a batch of 2 costs nearly what a batch of 16 does (0.44 against
  0.66 s per decision), so below 16 there is little time to save on this GPU.

## Experiment 2: where the time goes (coffee machine, seeds 10–12)

| N | encoder calls | encoder s | predictor calls | predictor s | encoder share | predictor ms/call | planner overhead |
|---|---|---|---|---|---|---|---|
| 2 | 20 | 2.70 | 41 | 3.9 | 41.1% | 75 | 3.9% |
| 16 | 20 | 2.62 | 41 | 5.2 | 33.6% | 116 | 5.2% |
| 64 | 20 | 2.48 | 143 | 17.0 | 12.7% | 115 | 2.1% |
| 256 | 20 | 2.55 | 551 | 64.2 | 3.8% | 115 | 1.4% |

The claim holds: encoder calls and seconds do not change with N, predictor seconds grow with it. About 1.6 s of the
encoder's 2.6 s is the first call's warm-up. A predictor call at batch 16 takes 115 ms here (268 ms on the 4090).

## Experiments 4 and 6: the cascade (final distance in cm; paired against 1B alone at the same N)

N = 64, re-score 16. Benchmark seeds (two replicates) and seeds 20–49 pooled, 150 episodes per arm:

| planner | reached | mean cm | planning s / decision | paired difference | 95% interval | verdict |
|---|---|---|---|---|---|---|
| 1B alone | 112/150 | 6.1 | 2.20 | | | |
| 22M + 1B | 109/150 | 6.4 | 0.92 | +0.3 | −0.8 to +1.3 | keeps |
| 50M + 1B | 113/150 | 6.1 | 1.03 | −0.0 | −0.9 to +0.9 | keeps |
| 22M alone | 90/150 | 7.0 | 0.37 | +0.9 | −0.1 to +1.9 | undecided |
| 50M alone | 109/150 | 6.5 | 0.48 | +0.4 | −0.6 to +1.4 | keeps |
| distilled 22M + 1B | 111/150 | 5.9 | 0.89 | −0.2 | −1.2 to +0.7 | keeps |
| distilled 22M alone | 114/150 | 6.2 | 0.36 | +0.1 | −0.8 to +0.8 | keeps |
| 1B alone at N = 20 (the cascade's planning time) | 86/150 | 7.8 | 0.93 | +1.7 | +0.6 to +2.9 | loses |

- On the benchmark seeds alone (60 episodes, `tables/e4_n0064.md`) every cascade keeps the outcome: 22M + 1B
  43/60, 50M + 1B 42/60, 100M + 1B 40/60 against 43/60, at 0.90, 1.00 and 1.18 s against 2.18 s.
- On seeds 20–49 alone the released 22M by itself loses (56 against 69 of 90 reached, +2.0 cm, +0.9 to +3.2).
- **Iso-latency at N = 64.** N<sub>iso</sub> = 20 by the rule in `experiments/studies/iso.py` (0.923 s against the
  cascade's 0.904 s, within the 5% tolerance). On the 60 benchmark episodes the difference is not resolved (+1.7
  cm, −1.0 to +4.5; 43 against 35 reached); pooled over 150 episodes the cascade is 1.5 cm closer (0.0 to 2.9) and
  reaches 23 more.
- **N = 16, re-score 4** (`tables/e4_n0016.md`): 22M + 1B 31/60 at 0.52 s against 1B alone 29/60 at 0.66 s, a
  saving of a fifth. Iso-latency: N<sub>iso</sub> = 9 (0.51 s); 1B alone there reaches 15/60 and ends 3.2 cm
  further (0.7 to 5.8).
- **Small models alone at N = 256** (`tables/e4_n0256_alone.md`): 100M reaches 43/60 like 1B; 50M 37/60; 22M 31/60.
- Peak GPU memory: 9.9 GiB for 1B alone, 11.3 GiB with a 22M draft loaded beside it, 7.8 GiB for 22M alone.
- The cascade's elite count comes from the re-scored candidates (4 of 16) and 1B alone's from all of them (16 of
  64): the two arms differ in that as well as in who scores what.

## Experiment 5: the cascade with int8 1B (SmoothQuant W8A8 target, fp16 draft; 60 episodes)

| planner, N = 64 | reached | mean cm | planning s / decision | peak GiB | verdict against fp16 1B alone |
|---|---|---|---|---|---|
| 1B alone, fp16 | 43/60 | 8.4 | 2.18 | 9.9 | |
| 1B alone, int8 | 40/60 | 8.2 | 2.59 | 9.0 | keeps |
| 22M + 1B, fp16 | 43/60 | 7.6 | 0.90 | 11.3 | keeps |
| 22M + int8 1B | 41/60 | 7.7 | 1.41 | 10.5 | keeps |
| 50M + int8 1B | 38/60 | 8.7 | 1.47 | 11.4 | keeps |
| 100M + int8 1B | 38/60 | 8.7 | 1.60 | 12.9 | keeps |
| distilled 22M + int8 1B | 39/60 | 8.5 | 1.29 | 10.5 | keeps |

The two speed-ups do not stack here, because int8 is not a speed-up on this machine: the median 1B call is 116 ms
in int8 and 118 ms in fp16, and two calls of each planner process spend 26 s and 16 s compiling. int8 saves 0.9 GiB.
The N = 16 table is in `tables/e5_n0016.md` (same picture; the distilled 22M + int8 1B reaches 35/60 at 0.90 s
against 29/60 at 0.66 s for fp16 1B alone).

## Distillation (handoff 4.7)

Plan, decision rules and the changes made to it: `reports/distill_20261202/plan.md`. The handoff asks that the plan
be approved and not changed part-way without the recipient's say; the recipient approved the outline and delegated
the rest for the night, and the changes made while training (section 9 and the dated entries of section 10) are
listed there for review. Code: `experiments/distill.py`. Data: 120 1B-alone episodes at N = 256 on seeds 100–139
(105 for training, 15 for validation), saved with `run --save-contexts`. One run is 4,000 steps on one GPU: 86
minutes with 1B in the loop, 30 minutes with the score and rank losses on saved rewards.

**Ranking on the held-out seeds 10–19** (540 groups; N = 64, re-score 16, 4 elites):

| draft | Spearman with 1B | 1B's elites kept | 1B's best kept |
|---|---|---|---|
| 22M released | 0.821 | 0.897 | 0.957 |
| **22M distilled (feature loss)** | **0.983** | **0.999** | **1.000** |
| 22M distilled without 1B in the loop (score + rank losses on saved rewards) | 0.966 | 0.995 | 0.996 |
| 50M released | 0.949 | 0.994 | 1.000 |
| 100M released | 0.949 | 0.995 | 0.998 |
| 300M released | 0.981 | 1.000 | 1.000 |

- **Step 1 of the decision rule passes**: the per-episode gain in elites kept over the released 22M is +0.102
  (95% interval +0.084 to +0.120) at N = 64 and +0.189 at N = 16 (`tables/distill_agreement_heldout.md`).
- **Step 2**: the cascade with the distilled draft keeps 1B's outcome (table above), as the released one did.
- **The variant** was chosen on the validation seeds: all reached an elite recall of 1.000 there, and the feature
  loss alone had the highest rank correlation (0.985). Adding the rank loss slowed training (it was worse than the
  starting point for the first 500 steps); a learning rate of 2e-4 was no better.
- **Leave one obstacle out** (trained on two, tested on the third; 900 groups per obstacle): rank correlation
  0.97, 0.93 and 0.98 (released: 0.81, 0.82, 0.82). Planning alone on the unseen obstacle the drafts reach 108 of
  150 (released 22M 90, 1B 112) but end 1.0 cm further than 1B (+0.2 to +1.8), so most of the gain transfers and
  not all of it (`tables/distill_loo_n0064.md`).

What this does and does not show: the distilled draft is trained on this benchmark's kitchen and planner settings.
It is tested on episodes, and in the leave-one-out runs on an obstacle, that it never saw. The next section tests
a longer planning horizon; another kitchen or another task has not been tested.

## Experiment 3: quantization of 1B

Tables and figures: `e3/`. On this machine only fp16, W8A8 (`w8a8_fused`, `w8a8_smooth`) and stock attention have
real kernels; W8A4 and QuaRot are simulated arithmetic (accuracy only). The int8 path timed here is the kernel
`torch.compile` generates; AMD's Composable Kernel int8 GEMM was not built or tried, so the speed result is for
this path and not for the hardware.

- **Speed and memory** (`e3/1b_ctx*_b*.md`): int8 is equal or slightly slower than fp16 at every batch size (for
  example 119.0 against 119.1 ms at batch 16, 355 against 350 ms at batch 64); weights go from 1,951 to 989 MB; the
  KV cache stays 6,020 MB.
- **Per-operation profile** (`e3/1b_ctx2_h2.md`, `e3/1b_ctx4_h5.md`), fp16, with one operation replaced by a no-op:
  RoPE 36 ms of a 120 ms step at batch 16 (43 of 74 ms at batch 1), MLP linears 27 ms, norms 22 ms, attention
  projections 18 ms, attention kernel 16 ms. The function that rotates queries and keys rebuilds its sine and
  cosine tables on each of its 320 calls per step.
- **Prediction error on the DROID holdout** (rollout L1; fp16 0.23093 on 1,024 clips, the published 0.2309):

| variant | L1 against fp16 |
|---|---|
| W8A8 plain | +1.81% (1,024 clips) |
| W8A8 SmoothQuant | +0.53% (1,024 clips) |
| W8A8 QuaRot | +0.37% (128 clips) |
| W8A4 plain | +115.8% (128 clips) |
| W8A4 SmoothQuant | +77.3% |
| W8A4 QuaRot | +49.9% |
| W8A4 QuaRot, input embedding kept at 8-bit activations | +12.6% |
| the same with a 4-bit KV cache | +14.0% |

- QuaRot leaves the unquantized 1B unchanged (relative difference 1.6e-14 in fp64, 4.4e-6 in fp32).
- **Tensor distributions** (`e3/1b.md` and four figures): the MLP input's peak-to-RMS ratio is 18.5 as released,
  9.5 after SmoothQuant and 3.0 after QuaRot. The input embedding reads encoder features that neither method
  reshapes, and it is the main source of 4-bit error.
- Not built: GPTQ and activation clipping for QuaRot; any real 4-bit or FP8 kernel. The simulated variants ran on
  128 of the 1,024 clips.

## A setting where 1B is needed (beyond the handoff; plan section 10)

The benchmark cannot show whether distillation matters where the big model does, because the released 50M alone
already keeps 1B's outcome there. A harder setting can: the toaster, horizon 5, 12 planning steps, CEM 5 then 3
iterations, N = 128, 4 elites in every arm (`envs/hard_arms.sh` has the command). The released drafts rank badly
here: the 22M keeps 73% of 1B's elites in its top 32, the 300M 96%.

Seeds 0–59 (60 episodes per arm; seeds 0–29 alone are in `tables/hard_n30.md`), paired against 1B alone. The
distilled draft is the run the plan's rule selects (highest validation elite recall); two other distilled drafts
are shown because they differ by more than the rule can tell apart:

| planner | reached | mean cm | planning s / decision | paired difference | 95% interval | verdict |
|---|---|---|---|---|---|---|
| 1B alone, N = 128 | 33/60 | 9.9 | 31.9 | | | |
| 1B alone, N = 48 (the cascade's planning time) | 23/60 | 14.3 | 12.0 | +4.4 | +0.7 to +8.2 | loses |
| released 22M + 1B (128 → 32) | 19/60 | 25.0 | 11.7 | +15.1 | +10.3 to +19.9 | loses |
| released 22M alone | 22/60 | 23.0 | 3.8 | +13.1 | +8.4 to +17.9 | loses |
| **distilled 22M + 1B (128 → 32)** | **29/60** | **10.7** | **11.6** | +0.7 | −0.9 to +2.5 | keeps |
| **distilled 22M alone** | **36/60** | **7.8** | **3.7** | −2.1 | −4.9 to +0.6 | keeps |
| distilled 22M, batch-16 run, + 1B | 35/60 | 7.7 | 12.1 | −2.2 | −5.3 to +0.7 | keeps |
| distilled 22M, batch-16 run, alone | 43/60 | 6.7 | 3.9 | −3.2 | −6.4 to +0.1 | keeps |
| distilled 22M, step-500 checkpoint, + 1B | 41/60 | 8.0 | 11.9 | −2.0 | −4.4 to +0.6 | keeps |
| distilled 22M, step-500 checkpoint, alone | 29/60 | 9.0 | 3.8 | −0.9 | −3.9 to +2.1 | keeps |

- **With the released draft the cascade fails here** and is no better than giving 1B the same 32 evaluations on
  its own candidates (seeds 0–29: 12/30 against 13/30 for 1B at N = 32). A draft that ranks unlike 1B hands it
  the wrong candidates.
- **Every distilled draft keeps 1B's outcome in both roles**: alone at an eighth of 1B's planning time, in the
  cascade at a bit over a third. Against the released 22M the chosen draft ends 15.2 cm closer alone (10.3 to
  20.1) and 12.3 cm closer in the cascade (8.0 to 16.7).
- **Ranking scores do not order the drafts by outcome.** The two finished runs are one elite of 304 apart on
  validation (0.993 and 0.987) and keep 0.971 and 0.980 of 1B's elites on held-out contexts, yet they reach 36
  and 43 of 60 alone and 29 and 35 in the cascade. The step-500 checkpoint ranks clearly worse (0.873 held-out)
  and has the best cascade (41 of 60). Against 33 for 1B, sixty episodes do not rank these drafts, and nothing
  here says a distilled draft beats 1B. The rule picked the run that turned out weaker than the batch-16 one.
- **At equal planning time** the chosen cascade (11.6 s) reaches 29 of 60 against 23 for 1B alone at N = 48
  (12.0 s) and ends 3.6 cm closer (0.0 to 7.5).
- **1B's re-scoring adds nothing measurable over the distilled draft alone here**; for the chosen draft the
  cascade ends 2.9 cm further than the draft alone (0.1 to 5.6).
- **Ranking on held-out contexts** (seeds 0–24, 300 groups, `tables/hard_agreement.md`): Spearman 0.63 → 0.92,
  1B's elites kept 0.73 → 0.97. The draft distilled on the benchmark reaches only 0.78 and 0.80 here, so the gain
  does not carry over from the two-step problems to the ten-step ones.
- **The other direction does carry over.** On the benchmark's held-out problems (three obstacles, N = 64) the
  chosen draft, trained on the toaster only, keeps 98.7% of 1B's elites (`tables/distill_agreement_cross.md`).
  Planning alone on the benchmark (150 episodes) it reaches 106 of 150 at 0.39 s per decision against 112 at
  2.20 s for 1B (+0.7 cm, −0.1 to +1.5, keeps); the batch-16 draft reaches 120 of 150 (−0.5 cm, −1.3 to +0.3)
  (`tables/pooled_n0064_harddraft.md`).
- **Training**: 55 1B-alone episodes of this setting (seeds 100–154), 2,000 steps of the feature loss. The chosen
  run used 32 candidates per step and learning rate 2e-4 (3.5 hours on one GPU), the batch-16 run 16 candidates
  and 5e-5 (2.1 hours). The losses that use only 1B's saved scores, which worked on the benchmark, did not here:
  held-out elites kept 0.62 and 0.72, no better than the released 22M.
- **Limits**: one obstacle, one kitchen, the same planner settings as the training data; other seeds only.

## RoPE fast path (beyond the handoff; follows from experiment 3's profile)

`rope/README.md`, `rope/bench_table.md`; patch in `outputs/rope/rope_cache.patch`, applied to this checkout and
off unless `RJ_ROPE` is set. `rotate_queries_or_keys` rebuilt its sine and cosine tables on each of 320 calls per
step. The patch builds positions and tables once per layout (`tables`), applies one rotation over the four slabs
instead of four (`fused`), and optionally stores rotated keys in the KV cache (`keys`).

- **Identity.** 54 of 54 saved rollouts per model (22M, 1B; cached and uncached paths, with cache eviction) are
  `torch.equal` to the unmodified code in every mode. The arms below end at the same distance after every step in
  210 of 210 episodes.
- **Per predictor step, 1B, fp16** (context 2, horizon 2): 72 → 30 ms at batch 1, 121 → 87 ms at batch 16,
  353 → 312 ms at batch 64. The small models gain 1.6 to 1.7 times at batch 16.
- **Planning seconds per decision** on the benchmark seeds (30 episodes per arm, outcomes identical):

| planner | reference path | `RJ_ROPE=fused` |
|---|---|---|
| 1B alone, N = 256 | 8.09 | 5.92 |
| 1B alone, N = 64 | 2.24 | 1.58 |
| 22M + 1B, N = 64 | 0.91 | 0.62 |
| 50M alone, N = 64 | 0.50 | 0.33 |
| distilled 22M alone, N = 64 | 0.36 | 0.24 |
| 1B alone, N = 16 | 0.65 | 0.51 |
| 22M + 1B, N = 16 | 0.53 | 0.31 |

All other tables in this report were measured on the reference path. Not tested: `torch.compile` (the int8
variants) and the NVIDIA machines.

## Caveats

- **Seeds.** The pooled N = 64 table mixes two planner-noise replicates of seeds 10–19 with one run of seeds
  20–49. The replicates share their tasks, so its intervals are somewhat narrower than 150 independent episodes
  would give; the per-set tables are in `tables/`.
- **The second operating point (N = 64)** is not the pre-registered N\*. It was chosen after the sweep and before
  any cascade result.
- **Reference attention.** SageAttention, the benchmark's default, does not run here, so every arm uses stock
  attention (`--attn sdpa`).
- **Simulator.** Every run uses `--defer-camera-rendering`, which gave the same commands and distances step for
  step as stock rendering on the check seed. It changes simulator time only, not planning time.
- **int8 planning times** include `torch.compile` in every planner process.
- **Distillation.** The drafts are trained on this simulator's kitchens and tested on other seeds (and, in the
  leave-one-out runs, on an obstacle left out). Nothing here tests another task or real-robot data. The smoke
  run's third criterion (the checkpoint loads into a cascade episode) was confirmed about 25 minutes after the
  full runs had been launched; it passed.
- **The harder setting** is the earlier "fast03" configuration on the new code base. Its numbers do not match the
  ones from the old checkout (seed 0 ends at 10.4 cm here, 1.5 cm there), so every reference was re-run and
  nothing from the old checkout is used.
- **Burst jobs were sometimes preempted and requeued.** A requeued job re-runs its unfinished episodes; every arm
  in the tables is complete.
- **`kernels.json` in the experiment 5 trials** names only the draft's variant (fp16) under `quant_requested`; the
  target's (`w8a8_smooth`) is in each run's `config.json` and `hardware.json`. Later snapshots record both.
- **Code state of the runs.** Jobs ran from snapshots under `~/robo_jepa_snap/` taken before this branch was
  committed; each snapshot records the base commit and its diff.

## Files

| what | where |
|---|---|
| Result directories (handoff) | `outputs/e1`, `e1r`, `e2`, `e4`, `e4r`, `e5`, `e5r`, `e6`, `e6r` (seeds 10–19; `r` = second planner-noise replicate), `d4`, `d4r`, `d5`, `d5r` (the same arms with a distilled draft), `e3` |
| Result directories (added) | `outputs/x`, `dx` (benchmark arms on seeds 20–49), `hard`, `hardx` (the harder setting, seeds 0–29 and 30–59), `rope4` (benchmark arms with `RJ_ROPE=fused`), `rope` (the RoPE prototype's checks) |
| Distillation | `outputs/ctx` and `outputs/hard/train_ctx` (saved planning contexts, about 230 GB), `outputs/distill/<run>/` (config, log, checkpoints; `final/` is the frozen draft), `outputs/distill/agree_*.json` |
| Distilled drafts | `outputs/distill/feat/final` (benchmark), `outputs/distill/hfeat_hi/final` (harder setting, the run the rule selects), `outputs/distill/hfeat_b16/final` (harder setting, batch-16 run) |
| Tables | `tables/`, regenerated by `make_tables.sh`; experiment 3 in `e3/`; RoPE in `rope/` |
| New code | `experiments/distill.py`, `experiments/studies/{nstar,compare,iso,module_profile}.py`, `run --save-contexts`, `--cascade-draft-checkpoint`, `--cascade-draft-quant`; experiment 3: `experiments/{quarot,profile_ops,distributions,kernels}.py`; `RJ_ROPE` in `app/robo_jepa/robo_jepa/models/utils/modules.py` |
| Cluster wrappers | `envs/` (`envs/README.md`) |
