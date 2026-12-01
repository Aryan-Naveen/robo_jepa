# Faster ObstacleReach evaluation and feasible task configurations

This note summarizes the evaluation and task changes on `aryan-benchmark-speedup` as of December 1, 2026. [Multy’s original fast-benchmark study](FAST_BENCHMARK.md) remains a separate historical report. All success rates below mean **final end-effector distance ≤5 cm from the actual goal-image pose**, after the full declared action budget. These are development-set results, not estimates of performance on the original task distribution or guarantees for a rerun.

## What changed

**Reduce planning work and shorten the task together.** The selected configuration uses a prediction horizon of **2**, **eight executed actions**, and **4 initial / 2 later CEM iterations**. The default task is still named `obstacle_reach`. It retains the CoffeeMachine in kitchen scene 0, but samples a **20–35 cm** start–goal distance band, anchors endpoints **5 cm below the fixture top**, and fixes direction to **left-to-right**: higher robot-base Y toward lower Y. In this scene that corresponds to increasing world X. The lateral clearance is **3 cm**.

These changes must be considered together: shortening the unchanged default task to horizon 2/eight actions failed the controlled seed-0 test. With the easier endpoint geometry, that same development seed succeeded in **113.4 s**, versus **274.1 s** for the default-geometry horizon-5/18-action reference: **2.42× faster end to end**, with planning reduced from **160.9 to 31.0 s**. Both reference runs already used CEM 4/2, so this comparison does not independently measure the benefit of lowering CEM iterations from the stock 15/10 schedule.

**Make planning and inputs more reliable.** The implementation uses the native 14-D RoboCasa proprioceptive state, with the training-time base-center and quaternion conventions. It exposes Gaussian action proposals, execution of the best sampled final plan, and an objective blending mean per-step and terminal goal similarity at weight **0.5**. The selected recipe uses a **0.12 m** action bound, **0.07 m** initial proposal std, std momentum **0.3**, one predictor step per action, and **25% elites** with a minimum of four. External/wrist objective weights are **1/0**; both cameras remain model inputs.

**Remove avoidable evaluation overhead.** Runs disable repeated report generation and FLOP counting and retain raw videos while skipping composite-video rendering. `--resume` can extend the number of trials without repeating completed episodes. The opt-in `--defer-camera-rendering` skips unused camera renders during controller substeps and pose queries. Its replay microbenchmark reduced mean action execution from **3.21 to 2.54 s**, with identical recorded robot state and controller-step counts; tiny image differences remained. This flag was **off in the reported benchmarks**, so its gain must not be added to their measured speedup.

The reported runs retain existing FP16/SageAttention inference; this work did not introduce a new forward-pass optimization. Models and simulators still restart each episode. At N64, about **31 s** is planning and **85 s** is everything else. Persistent workers are a promising next improvement, but have not been implemented.

## Measured success and runtime

| Configuration | Seeds | Success | Mean wall time | Ten-episode total |
|---|---|---:|---:|---:|
| Short task, mixed directions, 1B/N64 | 0–9 | 2/10 | 115.3 s | 19.21 min |
| Left-to-right, 1B/N64 | 10–19 | **7/10** | 116.0 s | 19.33 min |
| Same left-to-right task, 1B/N256 | 10–19 | **9/10** | 208.6 s | 34.76 min |
| Higher/closer endpoints, 1B/N64 | 10–19 | **10/10** | 106.5 s | 17.74 min |

Totals sum episode wall times, including model/simulator startup, reset, planning, execution, and outputs; gaps between separate invocations are excluded. One experiment ran on the RTX 5090 at a time.

The **N64→N256 comparison is paired on identical actual starts and goals**. Extra samples rescued seeds **13, 17, and 19**, but seed **11** regressed and remained the sole failure at **6.22 cm**. Mean planning time increased from **31.1 to 122.5 s**. Thus more sampling improved observed SR, but not monotonically on every seed. The mixed-direction and left-to-right rows use different seed cohorts and explicitly different task distributions.

The separate **10/10 variant** moves the endpoint anchor from 5 cm to **2 cm below the top** and reduces clearance from 3 cm to **1 cm**. No failed seed was replaced. This is an easier task, not a policy improvement; it is **not the default**. Reset poses can differ from requested sampler targets—by up to 7.5 cm in that set—which is why actual poses and target residuals are saved. Keeping the fixture present does not prove that each successful trajectory required sophisticated obstacle avoidance.

A 4B/N64 screen still failed original-task seed 13 at **11.20 cm** and stopped there; it is not a full model-size comparison. Earlier small paired N16/N64 checks and the incomplete smaller-model sweep do not establish a general capacity advantage. Full per-seed data, timings, and provenance are in [the sample-budget comparison](reports/reach_scaling_20261201/n256_comparison.md) and [configuration-search report](reports/reach_scaling_20261201/README.md).

## Reproduce and share

The original left-to-right **1B/N256 recipe is now the ObstacleReach default**:

```bash
python -m experiments run \
  --task obstacle_reach --model-size 1b --trials 10 \
  --models-dir models --output outputs/obstacle-1b
```

This uses seeds **10–19**, not 0–9. Changing only `--samples 64` selects the paired 7/10 setting. Explicit flags override defaults; `--preset legacy` restores the previous defaults, and the `smoke`/`full` presets retain their historical settings. Other tasks are unchanged. `1B` is accepted as an alias for `1b`.

For the easier 10/10 variant, use `bash reports/reach_scaling_20261201/reproduce_winner.sh "$PWD/outputs/obstacle-easier"`. Scripts use the active Python environment and `models/`, with `ROBOJEPA_PYTHON` and `ROBOJEPA_MODELS_DIR` overrides. They also accept `--dry-run` after the output path. Implementation and tests are now on this branch; historical source snapshots and paths remain in the reports for provenance. Integration validation ran **64 tests: 63 passed, one GPU-specific test skipped**, and dry-runs matched the recorded configurations.

## Current wrist-camera and scaling study

**Reproducibility update:** this study is paused while validating a rendering
fix. The historical 9/10 did not reproduce consistently. Repeated renders of an
unchanged scene varied by a few pixels with MSAA enabled, affecting CEM choices.
`--render-samples 0` removes the observed pixel variation; full-episode paired
verification is underway. Historical SR values above are measured results, not
guarantees for a rerun or for this new rendering setting. See the
[investigation and evidence](reports/reproducibility_20261201/README.md).

A new, bounded **five-hour study is in progress; its results are not yet included above**. It first compares wrist objective weights **0%, 10%, and 20%** on fixed task seeds, then validates promising choices across all ten. Multy’s non-speculative results motivate the camera-weight test: 0.8/0.2 improved mean final distance on his Toaster benchmark, although SR remained 2/5. We will retain successes from small models as well as failures and will not change task geometry to manufacture a scaling trend.

After selecting a fixed camera weighting, the plan is a paired **model-size × CEM-sample** grid: 100M, 300M, and 1B as the core, with 4B subject to remaining time; sample counts **16, 64, 256**. Plots will include success, final distances, progress and trajectories, time to success, wall/planning latency, encoder/predictor calls, throughput, and recorded memory metrics. Missing measurements will be labeled rather than filled with invented values. FLOP profiling, if completed, will be separated from timing runs. No speculative decoding or draft-model cascade is included, and task geometry and the 5 cm final-success threshold remain fixed.
