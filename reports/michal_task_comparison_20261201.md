# Michal branch comparison

**Branch clarification:** the user subsequently identified `michal-team-cascade`
as the intended branch. This document covers the older `michal` branch only;
see the [corrected comparison](michal_team_cascade_comparison_20261201.md).

Fetched `origin/michal`, head313ca78, on December1,2026. Latest commits concern
candidate-ranking agreement plots and shadow logging. No new task-run config or
new success-rate result was found among the committed artifacts. The existing
November28 report predates Michal's new commits and was inherited from the shared
branch. The exact command/config behind the trend shown to the user is still
needed to identify that specific experiment.

## Documented full benchmark versus our fast baseline

| Setting | Michal branch documented full benchmark | Our validated baseline |
|---|---|---|
| Object |CoffeeMachine|CoffeeMachine|
| Scene / seeds |0 /0–9|0 /10–19|
| Direction |random side|left-to-right|
| Height anchor |fixture body center|5cm below top; later9cm tests|
| Distance band |25–50cm|20–35cm|
| Clearance |3cm|3cm|
| Horizon / executed actions |5 /18|2 /8|
| Action repeat |2|1|
| CEM iterations initial/later |15 /10|4 /2|
| N for model-size comparison |64|256|
| Elite count |4|64|
| Proposal sampler |legacy radius-and-angle|Gaussian|
| Initial scale / translation bound |0.3 /0.3m|0.07 /0.12m; also tested std0.1|
| Std momentum |0.70|0.30|
| Final plan |elite mean|best sampled trajectory|
| Objective |terminal goal similarity|0.5 mean-stage +0.5 terminal|
| External/wrist weights |0.5 /0.5|1 /0|
| Model variant in documented report |unquantized /SDPA|FP16 /Sage|
| Rendering |default MSAA|MSAA0|
| Training-frame proprio correction |absent|present|
| Success criterion |final goal-image distance≤5cm|same|

The branch hardcodes0.3 action bound/scale,0.70 std momentum,0.5/0.5 view
weights and CoffeeMachine in its runner. The18-action/H5/CEM15+10/N64 values
come from its documented full reproduction command, not proof of an uncommitted
run's settings. Custom CLI overrides of the supported options may differ.

## What is actually reported

The inherited full benchmark reports100M **2/10,37.1cm** mean final goal error
versus1B **4/10,17.9cm**, at N64. Seed2 is especially informative:100M ends
38.5cm away while1B reaches0.6cm. This is a clearer mean-distance trend than an
easy-for1B/hard-for100M task:1B still fails6/10. Runtime is approximately8.5 versus
31.1 minutes per episode, much longer than our1.8 versus3.5 minutes. The actual
task distribution, compute budget, observations and planner all differ, so the
report does not isolate which difference creates the trend.

New code includes DROID held-out candidate fidelity and simulated shadow
agreement analysis. Candidate-ranking correlation/elite recall measure agreement
with a target model, not real-world correctness or task SR. No speculative planner
was enabled during this comparison.

## Suggested use

Obtain his new run's `config.json` and result summary first. If the referenced
trend is the existing full benchmark, use seed2 and a few fixed controls as
development diagnostics. Retain native-proprio and MSAA fixes, then test longer
horizons and less aggressive proposal distributions systematically, rather than
assuming an object change is responsible. A favorable development result needs
fresh-seed confirmation.100M150k versus1B300k remains a training-duration confound.

Sources on Michal's branch:

- [Reproduction commands](https://github.com/Aryan-Naveen/robo_jepa/blob/313ca78/REPRODUCE_REPORTS.md)
- [Inherited task report](https://github.com/Aryan-Naveen/robo_jepa/blob/313ca78/reports/obstacle_reach_100m_n16-512/README.md)
- [Runner](https://github.com/Aryan-Naveen/robo_jepa/blob/313ca78/experiments/runner.py)
- [New agreement plots](https://github.com/Aryan-Naveen/robo_jepa/blob/313ca78/experiments/spec_plots.py)
