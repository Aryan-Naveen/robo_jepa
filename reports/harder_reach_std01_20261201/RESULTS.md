# Harder ObstacleReach results

Study phase: **superseded_by_fixed_9cm**; running: **False**.

All runs use initial std0.1 m, N256, MSAA0, eight actions, horizon2 and left/right view weights1/0. Distances include task failures.

| Phase | Endpoint below top | Model | Success | Mean goal error | Median goal error | Mean env-target error | Mean episode | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| screen | below_07 | 100m | 1/1 | 1.61 cm | 1.61 cm | 1.61 cm | 110.0 s | 1.83 min |

Screening uses development seeds10,16; confirmation uses unused seeds20–22. The screen selects a candidate; it is not independent evidence for a scaling claim. Report confirmation separately. Checkpoint training duration differs: 100M150k versus1B300k.

See [protocol and methodology](README.md) and [machine-readable summary](summary.json).
