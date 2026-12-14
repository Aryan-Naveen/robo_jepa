# Results behind the report

The result files behind every table and figure of "Optimizing Planning Efficiency in RoboJEPA", and the scripts
that draw the figures. `./reproduce.sh` at the repo root rebuilds all of it into `outputs/reproduce/`: the tables
(`experiments/studies/report_tables.py`) and the seven figures. `figures/` also holds a rendered copy of each.

## Figures

Each script reads only files in `data/` and writes `<name>.pdf` and `<name>.png`. Run from the repo root.

| Figure | What it shows | Command |
|---|---|---|
| `n_sweep` | 1B alone: episodes reached and planning time against the number of candidates | `python report/figures/n_sweep.py report/data/n_sweep_outcomes.json report/data/baseline_times_4090.json report/figures/n_sweep` |
| `block_transforms` | one predictor block and where the offline and online transforms sit | `python report/figures/block_transforms.py report/figures/block_transforms` |
| `w8a8_recipes` | added prediction error and time per call of each 8-bit recipe | `python report/figures/w8a8_recipes.py report/figures/w8a8_recipes report/data/w8a8_recipes_4090.json` |
| `rope_fast_path` | time per call at each level of the RoPE fast path | `python report/figures/rope_fast_path.py report/data/rope_4090.json report/figures/rope_fast_path` |
| `released_drafter` | the released 22M as a drafter at the short and the long horizon | `python report/figures/released_drafter.py report/data/short_horizon_outcomes.json report/data/long_horizon_outcomes.json report/figures/released_drafter` |
| `distilled_drafters` | long horizon: a 22M alone by how it was trained, against the 1B | `python report/figures/distilled_drafters.py report/data/long_horizon_outcomes.json report/figures/distilled_drafters` |
| `equal_time` | episodes reached against planning time per decision, all planners | `python report/figures/equal_time.py report/data/short_horizon_outcomes.json report/data/baseline_times_4090.json report/data/planner_times_4090.json report/figures/equal_time` |

## Data files

| File | What it holds |
|---|---|
| `short_horizon_outcomes.json` | outcomes of every short-horizon planner: episodes, reached, final distance, and the paired difference to the 1B alone |
| `long_horizon_outcomes.json` | the same for the long-horizon planners over 200 episodes, one entry per trained drafter |
| `long_horizon_outcomes_first60.json` | the long-horizon planners on the first 60 of those episodes, the ones every planner ran (the long-horizon column of the report's drafting table) |
| `held_out_obstacle_outcomes.json` | short horizon, each obstacle planned with a drafter distilled on the other two |
| `elite_recall_short_horizon.md`, `elite_recall_long_horizon.md` | how many of the 1B's elites each drafter keeps in its top quarter, on held-out episodes |
| `n_sweep_outcomes.json` | 1B alone at N = 2 to 256 candidates, per obstacle and pooled |
| `baseline_times_4090.json` | planning time per decision of the 1B alone at N = 12 to 64 |
| `planner_times_4090.json` | planning time per decision of each planner, with and without the RoPE fast path |
| `rope_4090.json` | time per predictor call at each level of the RoPE fast path |
| `w8a8_recipes_4090.json` | time per 1B call and prediction error on DROID holdout clips of each W8A8 recipe |

## The two settings

- **Short horizon**: ObstacleReach, plans 2 steps ahead, 8 decisions, 64 candidates, CEM 4 then 2 iterations, three
  obstacles (coffee machine, toaster, paper-towel holder), 150 episodes per planner. `./reproduce.sh episodes`.
- **Long horizon**: toaster only, plans 5 steps ahead, 12 decisions, 128 candidates, CEM 5 then 3 iterations, 200
  episodes per planner. `./reproduce.sh long`.

## Where the numbers were measured

Every time is from an RTX 4090 (files ending in `_4090`). The episode outcomes were run on AMD Instinct MI325X GPUs
with PyTorch's built-in attention, because SageAttention does not compile there ([envs/rocm](../envs/rocm/README.md)).
The RoPE fast path is bit-identical to the reference path (`experiments/rope_check.py`), so it changes times only.
