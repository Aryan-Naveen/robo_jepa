# Harder ObstacleReach results

Study phase: **superseded_by_std01**; running: **False**.

All runs use N256, MSAA0, eight actions, horizon2 and left/right view weights1/0. Distances include task failures.

| Phase | Endpoint below top | Model | Success | Mean goal error | Median goal error | Mean env-target error | Mean episode | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| screen | below_07 | 100m | 2/2 | 3.36 cm | 3.36 cm | 4.85 cm | 110.3 s | 3.68 min |
| screen | below_07 | 1b | 2/2 | 3.15 cm | 3.15 cm | 4.72 cm | 208.4 s | 6.95 min |
| screen | below_09 | 100m | 1/2 | 4.84 cm | 4.84 cm | 6.07 cm | 108.3 s | 3.61 min |
| screen | below_09 | 1b | 2/2 | 1.22 cm | 1.22 cm | 2.09 cm | 206.5 s | 6.88 min |

Screening uses development seeds10,16,19; confirmation uses unused seeds20–24. The screen selects a candidate; it is not independent evidence for a scaling claim. Report confirmation separately. Checkpoint training duration differs: 100M150k versus1B300k.

See [protocol and methodology](README.md) and [machine-readable summary](summary.json).
