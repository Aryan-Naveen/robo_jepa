# Harder ObstacleReach: paired 100M versus 1B search

Status: running. Initial CEM action-search standard deviation is explicitly **0.1 m** for both models; std momentum remains0.3. This replaces the earlier0.07 search at the user’s request. Earlier results are preserved separately and are not pooled. This is an exploratory geometry search; no improved scaling
claim is established yet.

The repeatable baseline scored 7/10 for 100M and 8/10 for 1B, using 256 CEM
samples and seeds10–19. We now lower the endpoint-height anchor from 5 cm below
the CoffeeMachine top to **7 cm** or **9 cm** below the top. This increases the
vertical detour needed to pass over the obstacle. Direction, clearance, scene,
eight-action budget, horizon2, CEM settings, view weights1/0 and MSAA0 remain fixed.

Both models receive each starting scene and goal image; the controller checks
that saved scene metadata and goal PNGs agree exactly before accepting a pair.
Model order alternates by seed. All task failures and timing measurements are
retained. A runtime error stops the study for inspection.

## Prespecified selection and confirmation

Screen both candidates on development seeds **10, 16**. A candidate must
achieve at least two successes out of two with 1B and strictly more successes
than 100M to qualify. Among qualifying candidates, rank by success-count gap,
then 1B successes, then lower 1B mean final distance. Only the winner is tested
on unused confirmation seeds **20–22**. Do not pool development and confirmation
results into an allegedly untouched evaluation. If neither qualifies, report
that result without substituting favorable seeds.

Success remains final distance to the goal-image pose ≤5 cm. Report success,
mean and median goal-image error, mean environment-target error, average episode
time and total benchmark time for both models. Training durations differ:
100M uses its available150k checkpoint, while 1B uses300k. These experiments
compare released checkpoints, not capacity at matched training compute.

Controller: `experiments/studies/harder_reach_std01.py`. Protocol, source hashes,
commands, raw episodes, selection and progress are retained under
`outputs/harder_reach_std01_20261201/`. The original five-hour deadline remains
**2026-12-01 21:18:14 UTC (4:18:14 PM Eastern)**; incomplete cells will be labeled.
