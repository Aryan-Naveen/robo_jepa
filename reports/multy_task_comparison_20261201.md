# Multy's latest branch versus our ObstacleReach experiments

Reviewed remote `multy/spec_dec` at commit
`b2506ee6b0b4faacd9b7167727e3eac81679602a`, fetched December1,2026.
The older `multy-quantize` remote branch no longer exists; its local tracking ref
is stale. No speculative/cascade planner was enabled or imported.

## What his results actually establish

His fast Toaster recipe reports100M **2/5,17.3cm** mean goal error in
[FAST_BENCHMARK.md](https://github.com/Aryan-Naveen/robo_jepa/blob/b2506ee6b0b4faacd9b7167727e3eac81679602a/FAST_BENCHMARK.md).
The newer **standalone1B N32 baseline** reports **2/5,17.2cm** in
[SPEC_DEC_CASCADE.md](https://github.com/Aryan-Naveen/robo_jepa/blob/b2506ee6b0b4faacd9b7167727e3eac81679602a/SPEC_DEC_CASCADE.md).
Thus the final fast recipe does not establish a strong100M/1B separation either.
An earlier, larger-action Toaster experiment reported27.3cm versus17.4cm, but it
used different planner settings. Do not mix those results with the final recipe.

## Task and planner differences

| Setting | Multy's documented fast recipe | Our current object screen |
|---|---|---|
| Object | Toaster | Toaster and StandMixer; prior CoffeeMachine |
| Direction | Random choice of side | Fixed left-to-right |
| Requested endpoint height | Fixture body-center height, with jitter | Explicit5cm below top; prior7/9cm experiments |
| Start/goal distance band |15–50cm|20–35cm; StandMixer20–45cm|
| Obstacle clearance |3cm|3cm|
| Horizon / executed actions |5 /16|2 /8|
| Model transitions per planned action (`action_repeat`) |2|1|
| Candidate count / CEM iterations |32 /5 initial,3 later|256 /4 initial,2 later|
| Elites |4 at N32|64 at N256|
| Translation proposals |Legacy radius-and-angle distribution|Gaussian|
| Initial scale / translation cap |0.1m /0.1m|0.07m /0.12m; also tested0.1m std|
| Std momentum |0.70|0.30|
| Final plan |Fitted elite mean|Best final sampled trajectory|
| Objective |Equal sum of goal similarities along horizon|0.5 mean-stage +0.5 terminal similarity|
| Left/wrist weights |0.8 /0.2|1 /0|
| Predictor |INT8 SmoothQuant + Sage|FP16 weights + Sage|
| Rendering |Default multisampling|MSAA0, verified repeatability|
| Proprioception |Manual mobile-base-body transform|Corrected native training-frame observables|

At our horizon2, the objective gives25% weight to the first predicted endpoint
and75% to the second. Multy's longer horizon and action repetition involve ten
model transitions per candidate, versus two in ours. A larger horizon may expose
differences in longer-term prediction, but that remains a hypothesis to test.

The proprioception difference is substantive: his branch still packs state
relative to the floor-level mobile-base body; our prior validated correction uses
the training base-center site/native quaternion convention. Retain that correction
and MSAA0 when testing his recipe; copying an old checkout changes observations
as well as task/planner parameters.

## Numeric std equality is not proposal equality

His sampler draws uniform radius r in[0,1] and two uniform angles, then scales
the resulting vector. At isotropic scale0.1 and initial zero mean, its average
translation norm is5cm and component stds are approximately2.89,2.89,4.08cm.
Our Gaussian std0.1 means10cm per component before clipping.

A deterministic200,000-proposal CPU check found:

| Initial proposal | Mean norm after cap | Fraction clipped |
|---|---:|---:|
| Multy legacy scale0.1, cap0.1 |5.00cm|0%|
| Our Gaussian std0.07, cap0.12 |9.63cm|40.1%|
| Our Gaussian std0.1, cap0.12 |10.95cm|69.5%|

These are initial zero-mean proposal statistics, not all subsequent CEM
iterations. [Data](multy_proposal_comparison_20261201.json).

On our9cm CoffeeMachine failures, seeds20/21 at std0.1, both models command
11.8–12.0cm moves on average but realize only0.79–1.28cm. All eight actions in
all four episodes exhaust200 controller substeps; none converge. Joint guards
and target-workspace clipping are not active. This demonstrates failed command
execution, but does not by itself prove collision or separate bad predicted
actions from intrinsic controller limitations. Making endpoints deeper risks
measuring this common failure mode rather than prediction quality.

## Recommended next experiment

1. Hold geometry fixed and compare actual proposal distributions, not just the
   std label: Gaussian0.07 versus legacy scale0.1, same translation cap and other
   settings. Record realized/commanded motion and controller convergence as well
   as success. This checks the large-action failure mode cheaply.
2. On a physically demonstrated detour, compare both models' rankings of a
   shared bank of viable and blocked action sequences at horizons2 and4. Score
   the same sequences in the simulator. Do not require CEM to discover a useful
   route before checking whether either model can recognize it.
3. If1B shows better route ranking, run a small paired horizon2/4 comparison on
   that difficulty range, then freeze the recipe for unused seeds. Test camera
   weights0.8/0.2 separately, rather than simultaneously changing every setting.

Prefer moderate, feasible detours that require several predictions to distinguish
routes over increasingly deep starts that trap both systems. A near/far goal or
occlusion ladder on Toaster is a hypothesis worth testing; no object is yet
validated as hard for100M and easy for1B. Current released checkpoints also differ
in training duration:100M150k versus1B300k. Report checkpoint-level comparisons,
equal-sample and equal-time results, and all tested configurations. A model-size
advantage cannot be guaranteed by benchmark design.
