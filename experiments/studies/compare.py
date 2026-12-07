# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Planners compared on the same episodes, paired (handoff.md, experiments 4 to 6 and section 7).

    python -m experiments.studies.compare [--json out.json] \\
        "1B alone=outputs/e1/1b_*/n0128" "22M + 1B=outputs/e4/22m_1b_*/n0128" ...

Each argument is `label=<glob of run directories>`; the first is the reference. An episode is (obstacle, seed,
planner seed offset), so every arm must be given the same sweeps as the reference. Per arm: episodes, reached,
mean and median final distance, planning seconds per decision split into target and draft, peak GPU memory, and
against the reference the paired mean difference with a 95% bootstrap interval and the handoff's verdict:

  keeps      at most one seed in ten fewer reached, and the interval includes zero or lies on the closer side
  loses      three or more in ten fewer reached, or the interval wholly on the further side
  undecided  anything else
"""
import glob
import json
import random
import statistics as st
import sys
from pathlib import Path


def bootstrap(values, n=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(st.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def load(pattern):
    """{(obstacle, seed, planner seed offset): metrics} over the run directories matching `pattern`."""
    rows = {}
    for run in sorted(glob.glob(pattern)):
        config = json.loads((Path(run) / "config.json").read_text())
        key = (config.get("obstacle_class", "CoffeeMachine"), config.get("planner_seed_offset", 0))
        for m in sorted(Path(run).glob("trial_*/metrics.json")):
            r = json.loads(m.read_text())
            rows[(key[0], r["seed"], key[1])] = r
    return rows


def paired(ref, arm):
    """Paired difference in final distance (cm; negative = closer than the reference) and the verdict."""
    common = sorted(set(ref) & set(arm))
    diff = [100 * (arm[e]["final_distance_m"] - ref[e]["final_distance_m"]) for e in common]
    lo, hi = bootstrap(diff)
    fewer = sum(ref[e]["success"] for e in common) - sum(arm[e]["success"] for e in common)
    n = len(common)
    if fewer >= 0.3 * n or lo > 0:
        verdict = "loses"
    elif fewer <= 0.1 * n and lo <= 0:
        verdict = "keeps"
    else:
        verdict = "undecided"
    return {"n": n, "mean": st.fmean(diff), "lo": lo, "hi": hi, "reached_fewer": fewer, "verdict": verdict}


def summary(rows):
    d = [100 * r["final_distance_m"] for r in rows.values()]

    def per_decision(module):
        return st.fmean((r["modules"][module]["latency_total_s"] if r["modules"].get(module) else 0.0)
                        / r["planning_steps_executed"] for r in rows.values())

    peaks = [m["peak_allocated_bytes"] for r in rows.values() for m in r["modules"].values()
             if m and m.get("peak_allocated_bytes")]
    return {"episodes": len(d), "reached": sum(r["success"] for r in rows.values()), "mean_cm": st.fmean(d),
            "median_cm": st.median(d),
            "planning_s_per_decision": st.fmean(r["planning_latency_total_s"] / r["planning_steps_executed"]
                                                for r in rows.values()),
            "target_s_per_decision": per_decision("predictor"), "draft_s_per_decision": per_decision("draft"),
            "peak_gib": max(peaks) / 2 ** 30 if peaks else None}


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    specs = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--json")]
    arms = {}
    for spec in specs:
        label, _, pattern = spec.rpartition("=")
        arms[label] = load(pattern)
    data, ref_label = {}, next(iter(arms))
    print("| planner | episodes | reached | mean cm | median cm | planning s / decision | target s | draft s | peak GiB "
          f"| paired difference to {ref_label} (cm) | 95% interval | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, rows in arms.items():
        if not rows:
            print(f"| {label} | 0 | | | | | | | | | | |")
            continue
        s = data[label] = summary(rows)
        cells = ["", "", ""]
        if label != ref_label:
            p = s["paired"] = paired(arms[ref_label], rows)
            cells = [f"{p['mean']:+.1f} (n = {p['n']})", f"{p['lo']:+.1f} to {p['hi']:+.1f}", p["verdict"]]
        peak = f"{s['peak_gib']:.1f}" if s["peak_gib"] else ""
        print(f"| {label} | {s['episodes']} | {s['reached']}/{s['episodes']} | {s['mean_cm']:.1f} | {s['median_cm']:.1f} "
              f"| {s['planning_s_per_decision']:.2f} | {s['target_s_per_decision']:.2f} | {s['draft_s_per_decision']:.2f} "
              f"| {peak} | {cells[0]} | {cells[1]} | {cells[2]} |")
    if out:
        Path(out).write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
