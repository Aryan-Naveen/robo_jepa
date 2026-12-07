# Poster figures: "Optimizing Planning Efficiency in RoboJEPA"

The data behind the poster's figures and the scripts that draw them. Every script reads only the JSON files in this
directory (one exception, noted below) and writes `<name>.pdf` and `<name>.png`. Run them from the repo root.

| Poster section | Figure | Command |
|---|---|---|
| 2. Predictor calls dominate latency | `plot1` | `python reports/poster/plot1.py outputs/e1_nstar.json reports/poster/board_4090_20261202.json reports/poster/plot1` |
| 3.1 Quantization, approach | `diagram_a1` | `python reports/poster/diagram_a1.py reports/poster/diagram_a1` |
| 3.1 Quantization, results | `plot_a1_error` | `python reports/poster/plot_a1_error.py reports/poster/plot_a1_error reports/poster/a1_grid_4090_20261202.json` |
| 3.2 RoPE optimization | `plot_a2` | `python reports/poster/plot_a2.py reports/poster/rope_4090_20261202.json reports/poster/plot_a2` |
| 4.2 The released 22M as a drafter, short and long horizon | `plot_b2_problem` | `python reports/poster/plot_b2_problem.py reports/poster/iso_outcomes.json reports/poster/b2_outcomes.json reports/poster/plot_b2_problem` |
| 4.2 Distilled 22M drafters | `plot_b2` | `python reports/poster/plot_b2.py reports/poster/b2_outcomes.json reports/poster/plot_b2` |
| 5. Putting it all together | `plot_iso` | `python reports/poster/plot_iso.py reports/poster/iso_outcomes.json reports/poster/board_4090_20261202.json reports/poster/timing_4090_20261202.json reports/poster/plot_iso` |

`plot1.py` also needs `outputs/e1_nstar.json`, which `python -m experiments.studies.nstar outputs/e1 outputs/e1r`
writes from the experiment-1 runs (`reports/mi325x_20261202/`).

## Data files

| File | What it holds | Measured on |
|---|---|---|
| `iso_outcomes.json` | Per-episode outcomes of every short-horizon planner (150 episodes each); written by `pool_iso.py` from `outputs/` | MI325X |
| `b2_outcomes.json` | Per-episode outcomes of the long-horizon planners (200 episodes each); written by `pool_b2.py` from `outputs/` | MI325X |
| `board_4090_20261202.json` | Planning time per decision of the 1B alone, N = 12 to 64 | RTX 4090 |
| `timing_4090_20261202.json` | Planning time per decision of each planner, with and without the RoPE optimization | RTX 4090 |
| `rope_4090_20261202.json` | Time per predictor call at each level of the RoPE optimization | RTX 4090 |
| `a1_grid_4090_20261202.json` | Time per 1B call and DROID holdout prediction error of each W8A8 recipe | RTX 4090 |

## The two settings

- **Short horizon** (everything except 4.2's long-horizon panels): ObstacleReach, plans 2 steps ahead, 8 decisions,
  N = 64, CEM 4 then 2 iterations, three obstacles, 150 episodes per planner.
- **Long horizon**: Toaster only, plans 5 steps ahead, 12 decisions, N = 128, CEM 5 then 3 iterations, 200 episodes
  per planner (`reports/distill_20261202/plan.md`, section 10).

Outcomes were run on the MI325X with stock attention (SageAttention does not run on ROCm; `envs/README.md`) and
times were measured on the RTX 4090. The RoPE optimization is bit-identical to the reference path, so it changes
times only (`reports/mi325x_20261202/rope/`).
