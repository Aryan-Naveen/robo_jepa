# Fixed9cm ObstacleReach: 100M versus1B

Study phase: **paused_for_std007_ablation**; running: **False**.

All runs use initial std0.1m and std momentum0.3, N256, MSAA0, eight actions, horizon2 and left/right view weights1/0. Distances include task failures.

| Phase | Endpoint below top | Model | Success | Mean goal error | Median goal error | Mean env-target error | Mean episode | Total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| confirmation | below_09 | 100m | 0/3 | 30.41 cm | 34.71 cm | 29.89 cm | 105.9 s | 5.30 min |
| confirmation | below_09 | 1b | 0/2 | 35.49 cm | 35.49 cm | 34.72 cm | 205.6 s | 6.85 min |

This fixed-geometry comparison uses eight unused seed pairs20–27. The9cm geometry was nominated after earlier development tests with std0.07; those results are not pooled here. Partial cells are preliminary. More seeds are needed to establish a reliable scaling effect. Checkpoint training duration differs: 100M150k versus1B300k.

See [protocol and methodology](README.md) and [machine-readable summary](summary.json).

Completed pairs: **2**. Only1B succeeded: **0**; only100M succeeded: **0**.
