# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""The report's tables, rebuilt from the result files in report/data/ (no GPU, no model).

    python -m experiments.studies.report_tables [--data report/data] [--out outputs/reproduce/tables.md]

  calls_table            time per predictor call and added prediction error of each recipe (RTX 4090)
  planners_table         short horizon: planning time per decision and episodes reached of each planner
  long_horizon_60_table  long horizon, the first 60 episodes: the same for the planners that all ran on them
  held_out_table         short horizon, drafters distilled without the obstacle they are tested on
  long_horizon_table     long horizon, 200 episodes: episodes reached, with the repeated distillation runs pooled
  headline               the combined planner against the 1B alone
"""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "report" / "data"

# (name in the table, variant in w8a8_recipes_4090.json); times and errors are relative to "fp16"
RECIPES = [("no transform", "w8a8_fused+sage"), ("diagonal, offline", "w8a8_smooth+sage"),
           ("diagonal, offline + online", "w8a8_smoothboth+sage"), ("Hadamard, offline", "quarot_w8a8_fused_offline+sage"),
           ("Hadamard, offline + online", "quarot_w8a8_fused+sage")]

# Planner rows: (name, episode in planner_times_4090.json or None when that planner was not timed, arm in the
# outcome file, note). Distillation changes only the drafter's weights, so a distilled drafter is not timed again: its
# rows carry the time of the same planner with the released 22M.
NOT_RETIMED = "not retimed: distillation changes only the weights"
PLANNERS = [("1B alone", "1b_n0064", "1B alone, N = 64", ""),  # short_horizon_outcomes.json
            ("W8A8 1B alone, RoPE fast path", "1bquarot_n0064_rope_keys", "W8A8 QuaRot 1B alone, N = 64", ""),
            ("Released 22M alone", "22m_n0064", "22M alone, N = 64", ""),
            ("Released 22M + 1B", "22m_1b_n0064", "22M + 1B, N = 64", ""),
            ("Distilled 22M alone", "22m_n0064", "distilled 22M alone, N = 64", NOT_RETIMED),
            ("Distilled 22M + 1B", "22m_1b_n0064", "distilled 22M + 1B, N = 64", NOT_RETIMED),
            ("Distilled 22M + W8A8 1B, RoPE fast path", "22m_1bquarot_n0064_rope_keys",
             "distilled 22M + W8A8 QuaRot 1B, N = 64", NOT_RETIMED)]
BASELINE, COMBINED = PLANNERS[0][0], PLANNERS[-1][0]
LONG_60 = [("1B alone", "hard_1b_n0128", "1B alone, N = 128", ""),  # long_horizon_outcomes_first60.json
           ("Released 22M alone", "hard_22m_n0128", "22M alone", ""),
           ("Released 22M + 1B", None, "22M + 1B", "not timed"),
           ("Distilled 22M alone", "hard_22m_n0128", "distilled 22M alone", NOT_RETIMED),
           ("Distilled 22M + 1B", None, "distilled 22M + 1B", "not timed")]
HELD_OUT = [("Distilled 22M alone", "22m_n0064", "22M distilled without this obstacle, alone", NOT_RETIMED),
            ("Distilled 22M + 1B", "22m_1b_n0064", "22M distilled without this obstacle + 1B", NOT_RETIMED)]

# (name, kinds of arm in long_horizon_outcomes.json that are pooled into the row)
LONG = [("1B alone", ("reference",)), ("Released 22M alone", ("released",)), ("Released 22M + 1B", ("released cascade",)),
        ("Distilled 22M alone (1B teacher)", ("distilled",)), ("Fine-tuned 22M alone (no teacher)", ("no teacher",))]


def _load(data, name):
    """The result file `<name>.json` in `data`."""
    return json.loads((Path(data) / f"{name}.json").read_text())


def calls_table(data=DATA):
    """Rows {name, ms, time_pct, error_pct}; the 1B rows against fp16 with FlashAttention, each RoPE row against the
    same model without the fast path."""
    grid = {r["variant"]: r for r in _load(data, "w8a8_recipes_4090")["rows"]}
    ref = grid["fp16"]

    def against_ref(name, variant):
        r = grid[variant]
        return {"name": name, "ms": r["step_ms"], "time_pct": 100 * (r["step_ms"] / ref["step_ms"] - 1),
                "error_pct": 100 * (r["l1"] / ref["l1"] - 1)}

    rows = [{"name": "1B, fp16, FlashAttention", "ms": ref["step_ms"], "time_pct": None, "error_pct": None},
            against_ref("1B, fp16, SageAttention", "fp16+sage")]
    rows += [against_ref(f"1B, W8A8 + SageAttention, {name}", variant) for name, variant in RECIPES]
    rope = {r["model"]: r for r in _load(data, "rope_4090")["rows"] if (r["shape"], r["batch"]) == ("2x2", 16)}
    for model, label in (("1b", "1B"), ("22m", "22M")):
        r = rope[model]
        rows.append({"name": f"{label}, fp16, RoPE fast path", "ms": r["keys"],
                     "time_pct": 100 * (r["keys"] / r["off"] - 1), "error_pct": 0.0})
    return rows


def _planner_rows(planners, timing, arms):
    """Rows {name, s_per_decision (None when not timed), reached, episodes, note}."""
    return [{"name": name, "s_per_decision": timing[episode]["s_per_decision"] if episode else None,
             "reached": arms[arm]["reached"], "episodes": arms[arm]["episodes"], "note": note}
            for name, episode, arm, note in planners]


def planners_table(data=DATA):
    """The planners at the short horizon (N = 64, three obstacles)."""
    arms = _load(data, "short_horizon_outcomes")
    return _planner_rows(PLANNERS, _load(data, "planner_times_4090")["episodes"], arms.get("arms", arms))


def long_horizon_60_table(data=DATA):
    """The planners at the long horizon (N = 128, toaster) on the first 60 episodes, which all of them ran."""
    return _planner_rows(LONG_60, _load(data, "planner_times_4090")["long_horizon"],
                         _load(data, "long_horizon_outcomes_first60"))


def held_out_table(data=DATA):
    """Short horizon, each obstacle planned with a drafter distilled on the other two (pooled over the three)."""
    return _planner_rows(HELD_OUT, _load(data, "planner_times_4090")["episodes"],
                         _load(data, "held_out_obstacle_outcomes"))


def headline(data=DATA):
    """The combined planner against the 1B alone: {speedup, baseline_s, combined_s, *_reached, episodes}."""
    rows = {r["name"]: r for r in planners_table(data)}
    base, both = rows[BASELINE], rows[COMBINED]
    return {"speedup": base["s_per_decision"] / both["s_per_decision"], "baseline_s": base["s_per_decision"],
            "combined_s": both["s_per_decision"], "baseline_reached": base["reached"],
            "combined_reached": both["reached"], "episodes": base["episodes"]}


def long_horizon_table(data=DATA):
    """Rows {name, runs, reached_pct (mean over runs), min_pct, max_pct, episodes} at the long horizon, N = 128."""
    arms, rows = _load(data, "long_horizon_outcomes")["arms"], []
    for name, kinds in LONG:
        pct = [100 * a["reached"] / a["episodes"] for a in arms if a["kind"] in kinds]
        rows.append({"name": name, "runs": len(pct), "reached_pct": round(sum(pct) / len(pct), 1),
                     "min_pct": min(pct), "max_pct": max(pct), "episodes": arms[0]["episodes"]})
    return rows


def render(data=DATA):
    """Every table as Markdown."""
    signed = lambda v, digits: "" if v is None else f"{v:+.{digits}f}%"
    h = headline(data)
    out = ["# Results, rebuilt from the result files", "",
           (f"**Headline.** The combined planner plans {h['speedup']:.1f}x faster than the 1B alone "
            f"({h['baseline_s']:.2f} to {h['combined_s']:.2f} s per decision) and reaches {h['combined_reached']} of "
            f"{h['episodes']} episodes against {h['baseline_reached']}."), "",
           "## Time per predictor call (batch 16, RTX 4090)", "",
           "| Predictor call | ms | Time | Added prediction error |", "|---|---|---|---|"]
    for r in calls_table(data):
        ms = f"{r['ms']:.0f}" if r["ms"] >= 100 else f"{r['ms']:.1f}"
        error = "0" if r["error_pct"] == 0 else signed(r["error_pct"], 2)
        out.append(f"| {r['name']} | {ms} | {signed(r['time_pct'], 1)} | {error} |")
    for title, rows in (("Short horizon (N = 64, 150 episodes, three obstacles)", planners_table(data)),
                        ("Short horizon, drafter distilled without the test obstacle", held_out_table(data)),
                        ("Long horizon (N = 128, toaster), first 60 episodes", long_horizon_60_table(data))):
        out += ["", f"## {title}", "", "| Planner | s per decision | Reached | Note |", "|---|---|---|---|"]
        for r in rows:
            seconds = "" if r["s_per_decision"] is None else f"{r['s_per_decision']:.2f}"
            out.append(f"| {r['name']} | {seconds} | {r['reached']} of {r['episodes']} | {r['note']} |")
    out += ["", "## Long horizon (N = 128, toaster), 200 episodes", "", "| Planner | Reached | Runs |", "|---|---|---|"]
    for r in long_horizon_table(data):
        spread = f"mean of {r['runs']} ({r['min_pct']:.1f} to {r['max_pct']:.1f}%)" if r["runs"] > 1 else "1"
        out.append(f"| {r['name']} | {r['reached_pct']:.1f}% | {spread} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", default=DATA, help="directory holding the result files (default: report/data)")
    p.add_argument("--out", help="also write the Markdown to this file")
    args = p.parse_args(argv)
    text = render(args.data)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
