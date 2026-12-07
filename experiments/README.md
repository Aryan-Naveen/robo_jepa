# Experiment reference

For installation, checkpoint downloads, and command-line examples, start with the **[root README](../README.md)**. This reference documents the experiment defaults, metric definitions, and historical results. The model and simulator implementation comes from [facebookresearch/robo_jepa](https://github.com/facebookresearch/robo_jepa).

## Defaults and local adjustments

| Task | Execution steps | Horizon | Scene | Task settings |
|---|---:|---:|---:|---|
| Reach | 5 | 1 | 0 | max distance 30 cm |
| ObjectReach | 5 | 1 | 0 | banana, max distance 15 cm |
| ObstacleReach | **8** | **2** | 0 | **20–35 cm**, left-to-right, 5 cm below fixture top, 3 cm clearance, CoffeeMachine |
| Push | 18 | 5 | 4 | flourbag001, 60-degree forward cone |

All tasks use state-delta embodiment ID **3**. ObstacleReach now defaults to the
validated original left-to-right recipe: **1B, N256, ten episodes, seeds 10–19**,
batch 16, CEM 4 initial / 2 later iterations, 25% elites (minimum four), Gaussian
proposals, best sampled final plan, stage-cost weight 0.5, action bound 0.12 m,
initial std 0.07 m, std momentum 0.3, one predictor step per action, and view weights
1/0. Both camera inputs remain present. Native RoboCasa proprioception matches the
training frame. FP16/Sage and CPU-staged loading are enabled; FLOPs and automatic
reports are off; raw videos are retained. Deferred camera rendering is opt-in.

This configuration measured **9/10 at 208.6 s/episode**. At N64, the same task was
7/10 at 116.0 s/episode. The easier endpoint/clearance variant scored 10/10 at N64;
it is available through the [reproduction script](../reports/reach_scaling_20261201/reproduce_winner.sh)
and is not the default. See [full paired results](../reports/reach_scaling_20261201/n256_comparison.md).

Explicit CLI arguments override task defaults. `--preset legacy` selects the old
settings, while `smoke` and `full` retain their historical geometry and planner defaults.
Reach, ObjectReach and Push defaults are unchanged: model 300M, N1024, CEM 15/10,
2% elites, action bound/std 0.3 m, equal camera weights and stock precision/attention.
`--init-std` remains a legacy spelling; use either it or `--robot-init-std`.
`--running-cost` is supported with legacy CEM; with Gaussian/best-plan controls,
use `--stage-cost-weight 1` for an all-step objective instead.

Reproduction scripts locate this checkout relative to their own path and use
`python` from the active environment and `models/` by default. Set `ROBOJEPA_PYTHON`
and/or `ROBOJEPA_MODELS_DIR` to override those locations. Append `--dry-run` after
the output-directory argument to inspect a script's resolved settings without a GPU run.

## Candidates ladder and report

The main question: does proposing more candidate action sequences per CEM iteration (N; legacy default1024, current ObstacleReach default256) raise success, and how much planning time does it cost? A ladder runs several N with everything else fixed and
the same episodes (task and planner seeds) for every N:

```bash
# 1. quick end-to-end check of runs, plots and videos (100M: N=16/64/256, 1 episode, 6 steps, CEM 3+2; ~15 min)
python -m experiments run --preset smoke --model-size 100m --output results/ladder_smoke_100m
python -m experiments report results/ladder_smoke_100m

# 2. the real ladder (N=16..1024, 10 episodes, 18 steps, CEM 15+10)
python -m experiments run --preset full --model-size 100m --output results/ladder_100m
python -m experiments report results/ladder_100m
```

Presets only fill options left unset, so `--preset full --trials 3 --samples 16 64 1024` works. Fairness rules:
N changes the number of sequential batches of 16 (same GPU shape per predictor call; N < 16 uses one smaller batch);
iterations, horizon and seeds stay fixed; elites are a fixed 2% fraction with a floor of 4 so that small N still
selects. Seeds run in the outer loop, so a partial ladder covers every N. A failed trial is recorded in
`failure.json` and the ladder continues; `--resume` retries it.

To add candidate counts to an existing ladder later, run again into the same directory with only the new N and the
same other options, e.g. `run --preset full --model-size 100m --samples 256 512 --output results/ladder_100m`. Each N
lives in its own `n<NNNN>/` subdirectory and the new counts are merged into `ladder.json`, so the report covers all of
them.

Cost: planning time is linear in N. Measured on one RTX 5090 (100M, ObstacleReach, 18 steps, horizon 5, CEM 15+10,
fast planner), one predictor call at batch 16 takes ~57 ms and an episode takes 3.6 / 5.2 / 8.5 / 14.8 min at
N = 16 / 32 / 64 / 128. Extrapolated: ~30 min at N=256, ~1 h at 512, ~1.6 h at 1024 per episode, so the full
16..1024 preset with 10 episodes is about 1.5 GPU-days at 100M. Larger models cost more per call.

`run --report` refreshes the report after every trial (on for legacy/other tasks, off for the new ObstacleReach default), and `report` can be run at any time,
also during a run: it reads only finished episodes and renders each episode's trajectory and video once
(`--force` re-renders). `report` writes `<dir>/report/README.md` with the summary table (success at `--success-distance` and at looser 10 and 15 cm thresholds, each with a 95% Wilson interval;
final distance mean ± SD and median/IQR, planning and predictor seconds per decision, ms per predictor call), the plots `time_vs_samples.png`,
`success_vs_samples.png`, `success_vs_time.png`, `distance_vs_step.png`, `trajectories.png` (top-down paths with the
obstacle, episodes x N), and per episode `episodes/<run>_seed<k>/trajectory.png` (top-down + side view) and
`video.mp4` (goal and current camera images, path so far, distance curve). The obstacle footprint and goal come
from the env's reset observation, saved per trial in `scene.json`.

`report --compare <run or ladder> ...` adds other runs, typically another model size on the same seeds, as extra
rows in the tables, ◆ markers in the success, distance and time plots, and extra columns in the trajectory grid. The
report states which settings differ, if any. The list is saved in `report/report.json`, so later refreshes (including
the automatic one during `run`) keep it; `--compare` with no value clears it. Example:
`python -m experiments report results/ladder_100m --compare results/ladder_300m/n0064`.

Planner overhead fixes (`--fast-planner`, on by default; `experiments/fast_planner.py`): the rollout state stays on
the GPU instead of a ~64 MB GPU->CPU copy per step, and the per-batch `gc.collect()` (~0.16 s) is skipped. Numerics
are unchanged; both overheads grow with N and would otherwise hide predictor speed-ups.

## Fast ObstacleReach benchmark

The historical ObstacleReach run (`--preset legacy`, CoffeeMachine, 18 steps, N up to 1024, CEM 15+10, 10 episodes) takes hours per model.
For iterating on planner and model changes, a cheaper setting that still separates model sizes:

```bash
python -m experiments run --preset legacy --task obstacle_reach --model-size 100m --obstacle-class Toaster \
  --reach-min-distance 0.15 --planning-steps 16 --horizon 5 --cem-iterations 5 --later-cem-iterations 3 \
  --samples 32 --trials 5 --maxnorm 0.1 --init-std 0.1 --running-cost --view-weights 0.8 0.2 \
  --quant w8a8_smooth --attn sage --output results/toaster_bench_100m/n0032
```

About 12 minutes for 5 episodes on one RTX 5090 (100M; roughly 42 s start-up and 5 s of simulation per step per
episode on top of planning). The options, all recorded in the run config only when set so older runs still `--resume`:

| Option | Effect | Default |
|---|---|---|
| `--obstacle-class` | robocasa fixture used as the ObstacleReach obstacle. Start and goal sit on opposite sides of it, so a narrower fixture gives shorter paths; scene 0 also has `Toaster` (top 1.11 m, 19 cm lower than the coffee machine), `StandMixer`, `Accessory` | `CoffeeMachine` |
| `--maxnorm` | CEM per-step translation bound (m). DROID per-step moves: median 3 cm, 95th percentile 10 cm | `0.3` |
| `--init-std` | CEM initial translation std per decision (m) | `0.3` |
| `--view-weights LEFT WRIST` | per-view weights of the goal distance in elite selection | `0.5 0.5` |
| `--running-cost` | score the goal distance after every rollout step and sum it, instead of only the final step; uses `experiments/planner_cem.py`, which otherwise reproduces `mpc_utils.cem` exactly | off |

100M, toaster, 16 steps, horizon 5, N=32, CEM 5+3, int8 SmoothQuant + SageAttention, seeds 0–4 (start distance
37.8 cm), success = final distance ≤ 5 cm:

| setting | success | mean final distance | per seed (cm) |
|---|---|---|---|
| 0.3 m actions, final-step cost, horizon 5, 12 steps, fp16 | 0/5 | 27.3 cm | 7, 16, 24, 38, 50 |
| 0.1 m actions, final-step cost, horizon 3 | 1/5 | 33.2 cm | 0.7, 7.2, 54.7, 54.3, 49.2 |
| 0.1 m actions, running cost, horizon 3 | 2/5 | 32.3 cm | 0.9, 0.7, 55.1, 54.7, 50.1 |
| 0.1 m actions, running cost, views 0.5/0.5 | 2/5 | 31.2 cm | 0.6, 1.1, 54.1, 49.0, 51.1 |
| **0.1 m actions, running cost, views 0.8/0.2** | 2/5 | **17.3 cm** | 0.8, 0.7, 32.8, 36.8, 15.5 |
| 0.1 m actions, running cost, views 1.0/0.0 | 2/5 | 18.6 cm | 2.6, 1.4, 27.6, 27.5, 34.1 |

Smaller actions let the successful episodes settle on the goal (under 1 cm; the best 0.3 m episode ended at 7 cm).
Down-weighting the wrist camera fixes seeds 2–4: their goals lie low behind the toaster, where the wrist goal image
is almost plain counter, so with equal weights hovering over any empty counter scores well and the arm retreats. With
the 1B model at 0.3 m actions (first row's setting) the mean final distance is 17.4 cm against 27.3 cm for 100M.

## Quantized predictor variants

`run --quant <mode>` quantizes the predictor's linear layers right after loading (`experiments/quant.py`); the
encoder, norms, attention softmax and KV cache stay in floating point. Modes: `w8a16` (int8 weights, fp16 compute),
`w8a8` (int8 weights and per-token dynamic int8 activations, real int8 GEMM, eager), `w8a8_fused` (same numerics, the
quantize/GEMM/rescale chain compiled into one Triton kernel: the fast variant), `w8a8_fake` (the same rounding
simulated in fp32), and `fp16`. Each trial's `hardware.json` records the mode, the number of replaced layers and the
predictor size before and after.

int8 modes turn FLOP counting off: the counter sees no FLOPs in the int8 GEMM, and once it has run, later
`torch.compile`d calls fall back to eager (measured 4x slower), which would distort the timing being compared. The
multiply-adds equal those of the fp model of the same size. The first decision of each trial includes compile
warm-up.

Compare a variant with the stock model on the same seeds:

```bash
python -m experiments run --preset full --model-size 100m --samples 64 --quant w8a8_fused \
    --output results/quant_100m_w8a8_fused/n0064
python -m experiments report results/quant_100m_w8a8_fused/n0064 --compare results/ladder_100m/n0064
```

### SmoothQuant (`w8a8_smooth`)

`--quant w8a8_smooth` applies SmoothQuant (Xiao et al., ICML 2023; `experiments/smoothquant.py`) and then quantizes
exactly like `w8a8_fused`.

- **Why.** A few activation channels are large for every token, which makes per-token int8 activations lossy.
  SmoothQuant divides those input channels by s and multiplies the matching weight columns by s, with
  s_j = max|X_j|^α / max|W_j|^(1−α).
- **No runtime cost.** s⁻¹ is folded into the op before each linear: norm1 → qkv, norm2 → fc1, the V rows →
  attention proj, and predictor_norm → predictor_proj. So the speed is the same as `w8a8_fused`.
- **Not smoothed:** the GELU MLP's fc2 and predictor_embed have no foldable predecessor.
- **Options.** `--smooth-alpha` (default 0.7). `--calib-stats` (default `experiments/calib/droid_<size>.pt`).
- **Calibration data.** Stats ship for 100M, 300M and 1B: per-input-channel absmax of each predictor linear, from 64
  DROID holdout clips (seed 7) with KV-cached 9-step rollouts of the unquantized predictor. SmoothQuant uses them to
  pick the per-channel scale it moves from activations into weights, so each model size needs its own file. For
  another size or checkpoint, run the same recipe (needs the DROID holdout data and the encoder; the encoded clips
  are cached next to `--holdout-data`, so the encoder runs once):

  ```bash
  python -m experiments calibrate --model-size 50m   # writes experiments/calib/droid_50m.pt
  ```

  `--checkpoint-dir`/`--checkpoint-step` calibrate another checkpoint and `--out` writes elsewhere (then pass it to
  `run --calib-stats`). It reproduces the shipped 100M and 300M stats exactly (identical tensors).
- **Accuracy.** DROID holdout rollout L1 vs fp16 (1024 clips):

  | model | `w8a8_fused` | `w8a8_smooth` |
  |---|---|---|
  | 100M | +0.28% | +0.16% |
  | 1B | +1.81% | +0.52% |

- **Recorded.** `hardware.json` records α, the stats file and the number of smoothed layers.

### 8-bit attention (`--attn sage`)

`--attn sage` runs the predictor's attention with SageAttention (Zhang et al., ICLR 2025; `experiments/sage_attn.py`):
int8 QKᵀ after subtracting K's per-channel mean, fp16 PV. It combines with any `--quant`.

- **Install.** `pip install --no-deps sageattention==1.0.6` (Triton, no compile step).
- **Scope.** Unmasked, non-causal attention (the KV-cached planner path) uses the 8-bit kernel; anything else falls
  back to the stock dispatcher. `hardware.json` records `predictor_attention`.
- **Results** (predictor step at batch 16 with 4 context frames, RTX 5090; DROID holdout rollout L1 vs fp16, 1024 clips):

  | model | fp16 | fp16 + sage | `w8a8_smooth` | `w8a8_smooth` + sage |
  |---|---|---|---|---|
  | 100M step | 57.3 ms | 55.6 ms (−3%) | 52.6 ms (−8%) | 51.3 ms (−10%) |
  | 1B step | 255.3 ms | 238.2 ms (−7%) | 214.8 ms (−16%) | 196.7 ms (−23%) |
  | 100M L1 | – | +0.005% | +0.16% | +0.17% |
  | 1B L1 | – | +0.009% | +0.52% | +0.53% |

### Outlier fixes on the int8 kernel: diagonal or Hadamard, offline or online

W8A8 loses accuracy because a few activation channels are much larger than the rest. Each fix rewrites a linear as
y = W x = (W T⁻¹)(T x), so the int8 rounding sees T x; in exact arithmetic the function is unchanged
(`experiments/tests/test_e3_quarot.py`, `test_e3_w8a8_grid.py`).

- **Diagonal** (SmoothQuant; `experiments/smoothquant.py`): T = diag(s)⁻¹.
- **Hadamard** (QuaRot, Ashkboos et al., NeurIPS 2024; `experiments/quarot.py`): T = a randomised Hadamard rotation.
- **Offline**: T is folded into the weights and the op in front of the linear once, at load. No run-time cost.
- **Online**: T runs as a step at run time where nothing can be folded: the input of `mlp.fc2` (after the GELU) and,
  for Hadamard, a mix across heads on the attention output.

| transform | applied | `--quant` | 1B step, with `--attn sage` | rollout L1 vs fp16 |
|---|---|---|---|---|
| none | – | `w8a8_fused` | 226 ms (−20.5%) | +1.81% |
| diagonal | offline | `w8a8_smooth` | 226 ms (−20.4%) | +0.52% |
| diagonal | online | `w8a8_smoothon` | 226 ms (−20.3%) | +1.78% |
| diagonal | both | `w8a8_smoothboth` | 227 ms (−20.2%) | +0.48% |
| Hadamard | offline | `quarot_w8a8_fused_offline` | 226 ms (−20.5%) | +0.51% |
| Hadamard | online | `quarot_w8a8_fused_online` | 237 ms (−16.6%) | +1.71% |
| Hadamard | both | `quarot_w8a8_fused` | 237 ms (−16.6%) | +0.39% |
| diagonal both, then Hadamard offline | | `quarot_w8a8_smoothboth_fused_offline` | 226 ms (−20.4%) | +0.46% |

RTX 4090, 1B, batch 16, 2 context frames, horizon 2; fp16 with stock attention is 284 ms; L1 on 128 DROID holdout
clips. Source: `reports/poster/a1_grid_4090_20261202.json`. The poster's recipe is `quarot_w8a8_fused` with
`--attn sage`.

- **Run.** `python -m experiments run ... --quant quarot_w8a8_fused --attn sage`, or the same names as `bench`
  variants (`quarot_w8a8_fused+sage`). The diagonal variants read the calibration stats of `w8a8_smooth`.
- **Run-time Hadamard.** Uses the CUDA kernel of `fast_hadamard_transform`
  (github.com/Dao-AILab/fast-hadamard-transform) where it is installed, else a half-precision GEMM. `bench` records
  which one ran (`hadamard_used`); `RJ_HADAMARD=tensor` forces the fallback.
- **Simulated variants.** `quarot_fp` (rotations only), `quarot_w8a8`, `quarot_w8a4`, `quarot_w4a4`, the `_kv<bits>`
  variants with a quantized KV cache, and `w8a4_fake`, `w4a8_fake`, `w4a4_fake` with their `_smooth` forms imitate
  the rounding in floating point. They give an error, never a speed or memory number: nothing narrower than W8A8
  has a kernel here.
- **Missing kernels.** `experiments/kernels.py` probes each variant's kernel on the device before loading a model. A
  variant that cannot run stops the run (`bench` writes its row as unavailable); none is replaced by another kernel
  silently. Each trial records what ran in `kernels.json`.
- **Diagnostics.** `python -m experiments.online_cost` times each run-time step of a variant by knocking it out;
  `python -m experiments.profile_ops` times every operation of a predictor call; `python -m experiments.distributions`
  and `plot_distributions` show the tensors a quantizer sees before and after each transform;
  `python -m experiments.quarot_check` checks that the rotations alone leave a released checkpoint's outputs
  unchanged. `envs/e3_w8a8_grid.sh` holds the commands of the table above.

### Speed, memory and error without the simulator (`bench`)

`python -m experiments bench --model-size <size> --variants fp16 w8a8_smooth w8a8_smooth+sage [--holdout]`
(`experiments/bench.py`) times KV-cached predictor rollouts on one planner-shaped input: batch 16, 4 context frames,
horizon 5, the GPU-state step. It reports ms per step, peak memory and KV-cache size. `--holdout` adds the DROID
holdout rollout L1 (scripts/evals/eval_droid_holdout.py, 1024 clips). Steps and expected numbers:
[QUANTIZATION.md](../QUANTIZATION.md).

## RoPE fast path (`RJ_ROPE`)

The reference `RoPEAttention.forward` rebuilds the token positions and the sine and cosine tables on every call.
The environment variable `RJ_ROPE` selects a faster path with the same output bit for bit
(`app/robo_jepa/robo_jepa/models/utils/modules.py`):

| `RJ_ROPE` | what it does |
|---|---|
| unset or `off` | the reference path |
| `tables` | positions and tables built once per token layout |
| `fused` | `tables`, and one rotation in place of four |
| `keys` | `fused`, and keys enter the KV cache already rotated |

```bash
RJ_ROPE=keys python -m experiments run --preset full --model-size 1b --samples 64 --output results/rope/n0064
```

- **Saving** (RTX 4090, planning time per decision, N = 64, `keys`): 1B alone 4.66 → 4.30 s, 22M alone
  0.31 → 0.22 s, 22M + 1B 1.50 → 1.31 s (`reports/poster/timing_4090_20261202.json`).
- **Identity.** `experiments/tests/test_rope_cache.py` (set `RJ_ROPE_TEST_DEVICE=cuda` to run it under fp16
  autocast on a GPU), and `python -m experiments.rope_check dump` then `compare`, which checks saved rollouts of the
  released checkpoints with `torch.equal`. `hardware.json` records the mode of every trial.

## Faster evaluation without faster forward passes

- Screen on three fixed **complete** episodes before promoting finalists to a
  separate held-out evaluation. This costs roughly 30% of ten episodes, but is
  a development screen, not a precise success-rate estimate. Reuse completed
  trials with `--resume`.
- Use saved-state, fixed-candidate-bank scoring for cheap model and sample-count
  diagnostics. Nested prefixes reuse scores across sample counts; adaptive CEM
  populations cannot generally be reused after their elite refits diverge.
  These diagnostics measure prediction/ranking, not closed-loop success rate.
- `--cem-iterations 6 --later-cem-iterations 4` uses 330 rather than 825
  candidate-horizon steps per batch for the default 18-action/H5 episode
  (2.5x fewer than 15/10). This changes the planner and requires validation.
- `--no-report --flops off` avoids repeated reporting and FLOP instrumentation.
  `--defer-camera-rendering` additionally disables the simulator's unused camera
  sensors during controller substeps and pose queries. Returned planner images
  are still explicitly rendered by `_build_obs`. This option is recorded in
  the run configuration and defaults off; it does not reduce controller steps.
  A scene-0/seed-0 replay of three commands reduced action execution from
  3.21 to 2.54 seconds on average, with exact poses, joints, proprioception,
  rewards and substep counts. Images were not bit-identical: up to 195 of
  230,400 external-camera channel values differed by one uint8 level; wrist
  images matched exactly. This is a simulator microbenchmark, not a measured
  full-episode or success-rate improvement. Evidence and replay script:
  `outputs/eval_speed_20261201/`.
- Do not treat early success or a short trajectory prefix as equivalent to the
  final-distance metric. In the historical corrected 4B/N64 runs, all five final
  successes (out of eight) were still failures at step 15; skipping the last three
  steps would save only about 7% of planning time. A newly configured shorter
  episode also changes the horizon-shrinking schedule, so its trajectory need
  not equal the saved prefix.

Historical seed examples: in scene 0 / CoffeeMachine, seeds 0 and 2 both failed
at 100M/N16 and succeeded at 1B/N16; both failed at 4B/N16 and succeeded at
4B/N64. These are selected development demonstrations, not unbiased evidence of
monotonic scaling. Seed 1 failed even at 1B/N2048. Exact recipes and provenance
are in `reports/obstacle_reach_search_20261130/final_grid_metrics.json` and the
adjacent README. The corrected proprioception and planner controls are now included
in this branch. For historical commands, use `--preset legacy` and their recorded
overrides; the current ObstacleReach defaults intentionally differ.

## Draft model: speculative decoding and CEM cascade (`cascade`, no simulator)

`python -m experiments cascade --draft 100m --target 1b --holdout-data /abs/path/to/droid --out results/cascade/100m_1b.json`
(`experiments/cascade.py`, ~45 min) treats DROID holdout clips as planning problems: 2 context frames, the real
frame 5 steps later as the goal, the clip's own actions as a reference plan.

- **`verify`:** step-level speculative decoding. Times one target pass that checks k drafted frames against k cached
  target steps, and measures draft/target agreement (relative L2, cosine) with accepted steps per threshold.
- **`cascade`:** in CEM (same sampler, objective and elite update as `mpc_utils.cem`), the draft scores all N
  candidates and the target re-scores only the draft's top M (`--rescore 8 16 32`). Reports ranking agreement per
  CEM stage, and the final plan's quality and time per decision against target-only and draft-only CEM.

`--tests verify` or `--tests cascade` runs one part; `--n-cascade-clips 4 --cem-iters 3` is a quick check.

In RoboCasa runs: `run ... --model-size 1b --cascade-draft 100m --rescore 16` (`experiments/cascade_planner.py`).
CEM draws its candidates exactly as `mpc_utils.cem` does; the draft gets its own KV-cached context by replaying the
planner's warm-up steps. With `--rescore` ≥ `--samples` it matches the stock planner exactly. `--rescore-late M2
--late-from i` re-scores M2 from CEM iteration i on. Draft forwards are recorded as module `draft` in
`efficiency.json`/`summary.json`; planning time per decision includes them. The draft gets the target's `--quant`
variant (SmoothQuant with its own `experiments/calib/droid_<draft>.pt`) and `--attn`; `--cascade-draft-quant` gives it
its own.

### Distilling a better drafter (`experiments/distill.py`)

The drafter's only job is to rank a CEM iteration's candidates like the target, so it is trained on the planner's
own queries.

```bash
# 1. record the target-only planner: every decision's context, candidates and rewards -> <trial>/contexts.pt
python -m experiments run --model-size 1b --samples 64 --save-contexts --output outputs/ctx/train_Toaster
# 2. train a 22M student (starts from the released 22M; the 1B teacher runs in the loop)
python -m experiments.distill train --data outputs/ctx/train_* --val outputs/ctx/val_* --out outputs/distill/x
# 3. how often the target's elites are inside the drafter's top M, against the released drafters
python -m experiments.distill agree --data outputs/ctx/eval_* --drafts 22m 100m 22m=outputs/distill/x/checkpoint_best
# 4. plan with it
python -m experiments run --model-size 1b --samples 64 --cascade-draft 22m --rescore 16 \
    --cascade-draft-checkpoint outputs/distill/x/checkpoint_best --output results/distilled_22m_1b/n0064
```

- `train --target real` fits the frames the simulator showed instead of the teacher's predictions (fine-tuning on
  the task, no teacher); `--teacher`, `--teacher-checkpoint` and `--init` pick other teachers and starting points.
- `python -m experiments.distill check` verifies that a saved context restores and that the training path computes
  the planner's KV-cached rollout.
- `train` writes `<out>/checkpoint` (latest) and `<out>/checkpoint_best` (chosen on the validation groups by
  `--select`), each a directory with `config.json` and `world_model.pth.tar`. To plan with the drafter alone, link
  the encoder into it as `encoder.pth.tar` and pass `run --model-size 22m --checkpoint-dir <dir>`
  (`envs/hard_arms.sh` does both).
- Design, runs and results: `reports/distill_20261202/plan.md` and `reports/mi325x_20261202/README.md`.

### All three together

The poster's final planner: a distilled 22M drafter in fp16 scores all 64 candidates, the 8-bit 1B re-scores the
best 16, and both use the RoPE fast path.

```bash
RJ_ROPE=keys python -m experiments run --model-size 1b --samples 64 --quant quarot_w8a8_fused --attn sage \
    --cascade-draft 22m --cascade-draft-checkpoint <distilled 22M dir> --cascade-draft-quant fp16 --rescore 16 \
    --output results/final_stack/n0064
```

## Comparing planners from result files (`experiments/studies/`)

- `python -m experiments.studies.nstar <sweep dir> ...`: outcome and planning time against the sample size N.
- `python -m experiments.studies.compare "label=<glob of run dirs>" ...`: planners paired on the same episodes, with
  a bootstrap interval; the first is the reference.
- `python -m experiments.studies.iso --alone <glob> --cascade <glob>`: the sample size at which the target alone
  plans in the time a cascade takes.
- `python experiments/studies/module_profile.py <run dir> ...`: calls and seconds per module.

Running on an AMD (ROCm) Slurm cluster: [envs/README.md](../envs/README.md).

## Execution and resume behavior

A trial is one task seed and one episode, with task and planner RNG seeds `seed .. seed+trials-1`. Scene remains fixed unless changed with `--scene`. The planner RNG is reseeded at the first CEM call, independently of model-loading RNG consumption. A fresh simulator and planner process per trial isolates state and failures, but reloads weights. Encoder and predictor are explicitly frozen and put in eval mode. This interface supports single-GPU eager execution; larger models may need more GPU memory. Separate simultaneous runs need distinct `--port`, `--master-port`, and output directories.

The launcher waits for the simulator's listening message, bounds startup/trial duration, checks exit codes, and terminates its process groups on errors or interruption. A failed trial is recorded and the run continues; `--resume` retries it. Existing output is never silently overwritten. Resume requires identical arguments and unchanged checkpoint source metadata. The source commit, dirty status, model config, checkpoint locations/sizes/mtimes, runtime versions, and commands are saved. Checkpoint identity is based on metadata, not a cryptographic weight hash; resuming across code revisions should be avoided.

## Outputs and metric definitions

Every run contains `summary.json`, `trials.csv`, and `trial_<seed>/` directories with `metrics.json`, raw `efficiency.json`, simulator/planner logs, hardware metadata, NPZ trajectories and videos. `metrics.json` includes predictor totals for each planning decision. The summary pools module calls over completed trials.

| Metric | Definition |
|---|---|
| Success rate (SR) | Reach / ObjectReach / ObstacleReach: fraction of completed episodes whose **final** end-effector distance to the goal is ≤ `--success-distance` (default 5 cm, provisional). The goal is the end-effector position shown in the goal image (`--success-reference goal_pose`, default); `--success-reference target` uses the env's sampled target instead (see [goal image vs env target](#goal-image-vs-env-target)). The simulator's own `success` flag is that of the host task these reach tasks reuse as a backdrop (CloseStandMixerHead), so it is always False; it is kept as `env_success_any_step`. Push: any simulator `success=True`. Failed runs are listed separately and excluded from SR. |
| Task progress | Upstream normalized reward: mean per-action reward for Reach/ObjectReach, final reward for ObstacleReach/Push. Final, mean, and per-step rewards are also saved. |
| Final distance | End-effector distance (simulator world coordinates, metres) to the success reference after the last step; also saved per step (`distance_by_step`). Both variants are saved: `final_distance_goal_pose_m` and `final_distance_target_m` (the env's `reach_distance_to_goal`), plus the gap between the two goals, `goal_pose_to_target_m`. |
| Steps to success | 1-based index of the first executed action that meets the success condition, which equals planning decision index with this runner's execution prefix/substeps both fixed to 1. Null for unsuccessful episodes; mean includes successes only. Episodes still run their fixed budget after first success. |
| Output TPS | Sum of output visual latent tokens / sum of measured module forward times. One token is one embedding vector, excluding feature channels; predictor context output positions and all sampled candidates count. Not text tokens or successful robot actions. |
| Predictor latency | Synchronized wall time around the predictor forward, excluding state preprocessing/transfers outside that call. Includes CPU dispatch and profiling overhead. Total across all sampled actions, batch-call mean, and total time / sample-forwards are saved. The last is amortized latency, **not** independently measured batch-1 latency. |
| Encoder latency | Same measurement around encoder forward; includes goal, initial observation, and subsequent observation encodings. Image preprocessing outside the encoder is excluded. |
| Planning latency | Entire CEM call, including sampling/scoring and module instrumentation; does not include simulator execution or observation encoding. |
| Average memory | Mean PyTorch allocated GPU bytes sampled immediately before/after module calls. A boundary-sampled average, not a continuous time-weighted average. |
| Peak memory | Highest process allocated GPU bytes observed during that module's forwards. Includes resident weights and other tensors. Also reports peak increase above the pre-call baseline. These are **not** exclusive per-module memory totals and exclude simulator/driver/reserved allocations. |
| FLOPs/MACs | `torch.utils.flop_counter.FlopCounterMode` counts supported operations; MAC-equivalents = FLOPs/2. Includes supported attention/linear operations, not a complete hardware instruction count. |

`--flops once` (default) counts the first forward of each input shape and reuses that count for later forwards of
the same shape; those few counted forwards are flagged (`flops_counted`) and left out of the latency statistics,
because FlopCounterMode intercepts every op in Python (it roughly doubled predictor call time when applied to every
call). `--flops all` counts every forward (slow); `--flops off` disables counting. Attention FLOPs use our own formula (`experiments/instrument.py`, `sdpa_flops`) because torch's built-in one rejects grouped-query attention (fewer key/value heads than query heads), which the 1B and larger predictors use. Raw timing includes cold first calls; no hidden warmup is discarded. Both profiler mode and raw per-call records are saved so comparisons can use the same conditions. Single-GPU execution and synchronized measurement intentionally prioritize interpretable measurements over maximum asynchronous throughput.

## Previous experiment state

`baselines/obstacle_band25_300m.json` preserves the completed local 300M budget ladder: scene 0, seeds 0–2, one episode each, 18 steps, horizon 5, 25–50 cm band, 3 cm clearance. At N=1024 final rewards were 0.7701, 0.0189, 0.9811 (mean 0.5901). The new runner preserves the original first-CEM reseeding rule, but isolates trials in separate processes and changes instrumentation; these are reference results, not bit-for-bit expectations or evidence of full paper reproduction. Raw old videos/checkpoints/logs remain outside this fork. The original sweep's summary included old defaults and is deliberately not the new summary.

## Goal image vs env target

The reach tasks build the goal live: the env samples a target point, drives the arm toward it with a scripted
controller, and renders the goal image wherever the arm stops. The planner only sees that image, but the env's reward
and `reach_distance_to_goal` measure distance to the sampled target. When the controller stops short (on ObstacleReach
scene 0 this happens for 5 of seeds 0–9, by 12–20 cm, always vertically behind the obstacle), even perfect imitation of
the goal image scores as a miss against the target. The runner therefore scores against the goal-image pose by default
and reports the gap per episode (`goal_pose_to_target_m`, from `scene.json`). The gap also changes difficulty: goals
where the arm stopped high are easier than goals at counter level. Compare methods only on the same seeds.

## Validation and development

```bash
python -m unittest discover -s experiments/tests -v
python -m compileall -q experiments
```

Unit tests cover task configuration, invalid budgets, FLOP counting/output preservation (including count-once-per-shape), token/memory aggregation, missing success flags, success-only step counts, reach success from final distance (both references), and ladder/elite resolution. Use the smoke command in the [root README](../README.md#3-run-experiments) to validate your installed GPU/simulator environment. Full paper-scale results need a larger evaluation across scenes/seeds and have not been established by these smoke tests.

Validation on the local RTX 5090: the original seven unit tests passed; a one-step ObstacleReach trial with FLOP counting, a two-step cached ObstacleReach trial, and two two-step Reach trials without FLOP counting completed successfully. Resume skipped both completed Reach trials. These reduced-budget runs validate the pipeline, not policy quality. Later, all 10 unit tests passed, the smoke ladder ran end to end, and a 100M ObstacleReach ladder (N = 16/32/64/128, seeds 0–9) completed with no failed trials.
