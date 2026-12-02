# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Outcome and planning time against the sample size N for one planner, and N* (handoff.md, experiment 1).

    python -m experiments.studies.nstar outputs/e1 outputs/e1r [--json out.json]

Each argument is a sweep directory holding <arm>_<Obstacle>/n<N>/ run directories; several sweeps are replicates
(the same tasks with another draw of the planner's noise) and are pooled. An episode is (sweep, obstacle, seed).

The rule for N*, fixed before the curve was read (handoff section 8, decision 3, with two additions):
  plateau   the pooled mean final distance over N = 64, 128 and 256
  N passes  if its pooled mean is within 2 cm of the plateau and the 95% bootstrap interval of its paired
            per-episode difference to the largest N includes zero (or lies on the closer side)
  N*        the smallest N divisible by 4 such that it and every larger swept N pass
The additions: both replicates are pooled (60 episodes per N instead of 30), and every larger N has to pass too,
so that one lucky small N cannot set N*.
"""
import json
import random
import statistics as st
import sys
from pathlib import Path


def bootstrap(values, n=10000, seed=0):
    """95% percentile interval of the mean."""
    rng = random.Random(seed)
    means = sorted(st.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def pick(data, plateau_sizes=(64, 128, 256), margin_cm=2.0):
    """data: {N: {episode: final distance cm}}. Returns the plateau, a row per N and N*."""
    sizes = sorted(data)
    top = sizes[-1]
    plateau = st.fmean(x for n in plateau_sizes if n in data for x in data[n].values())
    rows = {}
    for n in sizes:
        common = sorted(set(data[n]) & set(data[top]))
        diff = [data[n][e] - data[top][e] for e in common]
        lo, hi = bootstrap(diff) if n != top else (0.0, 0.0)
        mean = st.fmean(data[n].values())
        rows[n] = {"episodes": len(data[n]), "mean_cm": mean, "pairs": len(common),
                   "diff_to_top_cm": st.fmean(diff), "diff_lo": lo, "diff_hi": hi,
                   "within_2cm": mean <= plateau + margin_cm, "interval_includes_zero": lo <= 0.0}
        rows[n]["qualifies"] = rows[n]["within_2cm"] and rows[n]["interval_includes_zero"]
    n_star = None
    for n in reversed(sizes):  # walk down from the largest N while everything passes
        if not rows[n]["qualifies"]:
            break
        if n % 4 == 0:
            n_star = n
    return {"plateau_cm": plateau, "plateau_sizes": [n for n in plateau_sizes if n in data], "margin_cm": margin_cm,
            "reference_n": top, "rows": rows, "n_star": n_star}


def load(sweeps):
    """{obstacle: {N: {(sweep, obstacle, seed): metrics}}} from <sweep>/<arm>_<Obstacle>/n<N>/trial_*/metrics.json."""
    out = {}
    for sweep in map(Path, sweeps):
        for m in sorted(sweep.glob("*/n[0-9]*/trial_*/metrics.json")):
            r = json.loads(m.read_text())
            obstacle = m.parts[-4].split("_", 1)[1]
            out.setdefault(obstacle, {}).setdefault(r["samples"], {})[(sweep.name, obstacle, r["seed"])] = r
    return out


def table(runs, title):
    print(f"\n### {title}\n")
    print("| N | episodes | reached (5 cm) | mean final cm | 95% interval | median cm | planning s / decision |")
    print("|---|---|---|---|---|---|---|")
    stats = {}
    for n in sorted(runs):
        rows = list(runs[n].values())
        d = [100 * r["final_distance_m"] for r in rows]
        lo, hi = bootstrap(d)
        plan = st.fmean(r["planning_latency_total_s"] / r["planning_steps_executed"] for r in rows)
        stats[n] = {"episodes": len(d), "reached": sum(r["success"] for r in rows), "mean_cm": st.fmean(d), "lo": lo,
                    "hi": hi, "median_cm": st.median(d), "planning_s_per_decision": plan}
        print(f"| {n} | {len(d)} | {stats[n]['reached']}/{len(d)} | {st.fmean(d):.1f} | {lo:.1f} to {hi:.1f} | "
              f"{st.median(d):.1f} | {plan:.2f} |")
    return stats


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    sweeps = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--json")]
    data = load(sweeps)
    result = {"sweeps": sweeps, "per_obstacle": {}}
    pooled = {}
    for obstacle in sorted(data):
        result["per_obstacle"][obstacle] = table(data[obstacle], obstacle)
        for n, rows in data[obstacle].items():
            pooled.setdefault(n, {}).update(rows)
    result["pooled"] = table(pooled, "pooled")
    rule = pick({n: {e: 100 * r["final_distance_m"] for e, r in rows.items()} for n, rows in pooled.items()})
    result["rule"] = rule
    print(f"\n### N* rule\n\nPlateau (pooled mean over N = {rule['plateau_sizes']}): {rule['plateau_cm']:.2f} cm; "
          f"within {rule['margin_cm']:.0f} cm means at most {rule['plateau_cm'] + rule['margin_cm']:.2f} cm.\n")
    print(f"| N | pooled mean cm | within 2 cm | paired difference to N = {rule['reference_n']} (cm) | 95% interval | "
          "interval includes zero | passes |")
    print("|---|---|---|---|---|---|---|")
    for n, r in rule["rows"].items():
        print(f"| {n} | {r['mean_cm']:.1f} | {'yes' if r['within_2cm'] else 'no'} | {r['diff_to_top_cm']:+.1f} | "
              f"{r['diff_lo']:+.1f} to {r['diff_hi']:+.1f} | {'yes' if r['interval_includes_zero'] else 'no'} | "
              f"{'yes' if r['qualifies'] else 'no'} |")
    print(f"\n**N\\* = {rule['n_star']}**")
    if out:
        Path(out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
