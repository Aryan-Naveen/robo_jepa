# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""The sample size at which the target alone plans in the time a cascade takes (handoff.md, experiment 6).

    python -m experiments.studies.iso --alone "outputs/e1*/1b_*" --cascade "outputs/e4*/22m_1b_*/n0064"

Rule, fixed before the cascade's outcome was compared: the planning time per decision of the target alone is
interpolated linearly between swept sample sizes; N_iso is the allowed size nearest to where it equals the
cascade's; the pair is accepted if the target's measured time at N_iso is within 5% of the cascade's.
Allowed sizes: up to 16 one batch of N; up to 32 two equal batches (N even); beyond that batches of 16.
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

TOLERANCE = 0.05


def equal_time_n(curve, target_s):
    """curve: {N: seconds per decision}, increasing in N over the bracket used."""
    sizes = sorted(curve)
    for a, b in zip(sizes, sizes[1:]):
        lo, hi = curve[a], curve[b]
        if min(lo, hi) <= target_s <= max(lo, hi) and lo != hi:
            return a + (b - a) * (target_s - lo) / (hi - lo)
    raise ValueError(f"{target_s:.3f} s is outside the swept times {curve}")


def nearest_allowed(n):
    """(N, batch size) of the runnable sample size nearest to n."""
    if n <= 16.5:
        size = max(2, round(n))
        return size, size
    if n <= 32:
        size = 2 * round(n / 2)
        return size, size // 2
    size = 16 * max(3, round(n / 16))
    return size, 16


def within(measured_s, target_s):
    return abs(measured_s / target_s - 1) <= TOLERANCE


def seconds_per_decision(pattern):
    rows = [json.loads(m.read_text()) for run in sorted(glob.glob(pattern)) for m in Path(run).glob("trial_*/metrics.json")]
    return st.fmean(r["planning_latency_total_s"] / r["planning_steps_executed"] for r in rows), len(rows)


def main(argv):
    alone, cascade = argv[argv.index("--alone") + 1], argv[argv.index("--cascade") + 1]
    curve = {}
    for run in sorted(glob.glob(alone + "/n[0-9]*")):
        curve.setdefault(int(Path(run).name[1:]), []).append(run)
    curve = {n: seconds_per_decision(alone + f"/n{n:04d}")[0] for n in sorted(curve)}
    target, episodes = seconds_per_decision(cascade)
    exact = equal_time_n(curve, target)
    size, batch = nearest_allowed(exact)
    measured = curve.get(size)
    print(json.dumps({"cascade": cascade, "cascade_s_per_decision": target, "cascade_episodes": episodes,
                      "alone_s_per_decision": curve, "equal_time_n": exact, "n_iso": size, "batch_size": batch,
                      "alone_s_at_n_iso": measured,
                      "within_tolerance": within(measured, target) if measured is not None else None}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
