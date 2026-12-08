# Corrected comparison: michal-team-cascade

User clarified the intended branch is `michal-team-cascade`, not `michal`.
Fetched head **b199781**. The earlier comparison to `michal` does not describe
this branch's task defaults.

Compared against `../robo_jepa_repro_fixed_20261201`, which produced our
MSAA0 baseline results:

- `OBSTACLE_DEFAULTS` dictionaries are identical (AST literal comparison).
- `robot_env.py`, `blocking_robot_env.py`, `robot_env_server.py`, and ordinary
  `app/robo_jepa/mpc/mpc_utils.py` are byte-identical.
- This includes the corrected native proprioception and optional MSAA control.

Default recipe on both branches: CoffeeMachine, scene0, seeds10–19,
left-to-right, endpoints5cm below top,20–35cm distance band,3cm clearance,
H2/eight actions, N256/batch16/CEM4+2, Gaussian std0.07, action cap0.12,
std momentum0.3, stage blend0.5, best sampled final plan, views1/0,
FP16+Sage. Our9cm tests, alternative objects and std0.1 experiments were explicit
overrides, not these defaults.

**Rendering caveat:** both branches expose `--render-samples 0`, but neither
enables it by default. Our repeatable baselines passed it explicitly. A run
without the flag can still have the MSAA reproducibility problem we diagnosed.

## Optional planner changes

The new branch adds target rescoring after candidate filtering by a draft model,
or by a regression trained on the target's own scores (`--surrogate-draft`).
These are opt-in. Without those options or running-cost mode, instrumentation
dispatches to ordinary CEM.

With cascade/surrogate enabled, elite count is derived from `rescore`, not total
candidate count. At N256 and elite fraction0.25, ordinary CEM uses64 elites;
rescore64 gives16 elites, and rescore16 gives4. Thus a trend with candidate or
rescoring budget can reflect changed search/refitting behavior, not just model
capacity. A surrogate-draft run uses the target and fitted regression; it is not
a standalone100M-versus1B task comparison.

No newly committed raw task results/configs were found that identify the user's
reported trend. `SPEC_DEC_CASCADE.md` retains the inherited older Toaster study,
so it cannot establish which task/settings Michal just ran. The most useful next
artifact is the actual run's `config.json`, `commands.json`, and summary/per-seed
metrics. Compare object/depth/direction/seed, render_samples, model variant,
initial std, N, rescore, elites, cascade_draft and surrogate_draft.

No cascade or surrogate execution was enabled in our experiments during this
read-only comparison.

Sources:
- [Runner defaults and elite calculation](https://github.com/Aryan-Naveen/robo_jepa/blob/b199781/experiments/runner.py)
- [Planner dispatch](https://github.com/Aryan-Naveen/robo_jepa/blob/b199781/experiments/instrument.py)
- [Cascade implementation](https://github.com/Aryan-Naveen/robo_jepa/blob/b199781/experiments/cascade_planner.py)
