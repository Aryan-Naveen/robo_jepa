"""Apply the pre-written N* rule to the experiment 1 sweep. No judgement calls.

The handoff requires the selection rule to be fixed BEFORE the curve is read, so
this file is committed before the sweep finishes and is not edited afterwards.
The rule, quoted from the handoff's open decision 3:

    The plateau is the pooled mean final distance over N = 64, 128, 256. N* is
    the smallest N within 2 cm of it whose paired difference to N = 256 has a
    95% interval that includes zero. N* has to be divisible by 4.

Decisions this file makes explicit, because the sentence above leaves them open:

* "pooled" means over every episode at those three sample sizes together -- all
  three obstacles and all ten seeds -- giving one scalar, not the mean of three
  per-N means. With equal episode counts per N the two agree anyway.
* "within 2 cm of it" is |mean(N) - plateau| <= 2.0 cm.
* "paired" pairs episodes by (obstacle, seed) against N = 256, so each pair is
  the same task with the same planner noise draw. The interval is a percentile
  bootstrap over those paired differences.
* Candidates are considered in ascending N, and the first one satisfying every
  condition wins. Divisibility by 4 is required because the cascade re-scores
  M = N*/4.

Usage:
    python ops/choose_nstar.py outputs/e1            # prints the calculation
    python ops/choose_nstar.py outputs/e1 --json out.json
Exit code is 0 when a unique N* is found, 2 when the rule cannot be applied
cleanly -- no candidate qualifies, or the inputs are incomplete. In that case it
reports why and chooses nothing, rather than relaxing the rule.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PLATEAU_NS = (64, 128, 256)
WITHIN_CM = 2.0
REFERENCE_N = 256
BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261202
DISTANCE_FIELD = "final_distance_goal_pose_m"


def read_sweep(root: Path):
    """{N: {(obstacle, seed): distance_cm}} from outputs/e1/1b_<obstacle>/n####/trials.csv."""
    per_n = defaultdict(dict)
    for trials in sorted(root.glob("1b_*/n*/trials.csv")):
        obstacle = trials.parent.parent.name.replace("1b_", "")
        n = int(trials.parent.name.lstrip("n"))
        with open(trials) as fh:
            for row in csv.DictReader(fh):
                if not row.get(DISTANCE_FIELD):
                    continue
                per_n[n][(obstacle, int(row["seed"]))] = float(row[DISTANCE_FIELD]) * 100.0
    return per_n


def reached_count(root: Path, n: int):
    hit = total = 0
    for trials in sorted(root.glob(f"1b_*/n{n:04d}/trials.csv")):
        with open(trials) as fh:
            for row in csv.DictReader(fh):
                if row.get("success") in ("True", "False"):
                    total += 1
                    hit += row["success"] == "True"
    return hit, total


def bootstrap_ci(diffs, iters=BOOTSTRAP, seed=BOOTSTRAP_SEED, alpha=0.05):
    """Percentile bootstrap interval for the mean of paired differences."""
    import random

    rng = random.Random(seed)
    k = len(diffs)
    means = []
    for _ in range(iters):
        means.append(sum(diffs[rng.randrange(k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="the sweep output directory, e.g. outputs/e1")
    ap.add_argument("--json", type=Path, help="also write the calculation as JSON")
    a = ap.parse_args()

    per_n = read_sweep(a.root)
    if not per_n:
        print(f"no trials found under {a.root}", file=sys.stderr)
        return 2

    print("sample sizes found:", ", ".join(str(n) for n in sorted(per_n)))
    print(f"{'N':>5} {'episodes':>9} {'mean cm':>9} {'reached':>9}")
    for n in sorted(per_n):
        hit, total = reached_count(a.root, n)
        print(f"{n:>5} {len(per_n[n]):>9} {statistics.fmean(per_n[n].values()):>9.2f} "
              f"{f'{hit}/{total}':>9}")

    missing = [n for n in PLATEAU_NS if n not in per_n]
    if missing:
        print(f"\nCANNOT APPLY THE RULE: the plateau needs N = {PLATEAU_NS} and "
              f"{missing} are missing.", file=sys.stderr)
        return 2

    plateau_values = [v for n in PLATEAU_NS for v in per_n[n].values()]
    plateau = statistics.fmean(plateau_values)
    print(f"\nplateau = pooled mean over N = {', '.join(map(str, PLATEAU_NS))} "
          f"({len(plateau_values)} episodes) = {plateau:.2f} cm")
    print(f"band    = within {WITHIN_CM:.1f} cm, i.e. mean(N) <= {plateau + WITHIN_CM:.2f} cm "
          f"and >= {plateau - WITHIN_CM:.2f} cm")

    ref = per_n.get(REFERENCE_N, {})
    rows, chosen = [], None
    print(f"\n{'N':>5} {'div4':>5} {'mean cm':>9} {'in band':>8} {'pairs':>6} "
          f"{'Δ vs 256':>9} {'95% CI':>18} {'CI has 0':>9}")
    for n in sorted(per_n):
        keys = sorted(set(per_n[n]) & set(ref))
        diffs = [per_n[n][k] - ref[k] for k in keys]
        mean_n = statistics.fmean(per_n[n].values())
        in_band = abs(mean_n - plateau) <= WITHIN_CM
        div4 = n % 4 == 0
        if diffs:
            lo, hi = bootstrap_ci(diffs)
            delta = statistics.fmean(diffs)
            has0 = lo <= 0.0 <= hi
            ci = f"[{lo:+.2f}, {hi:+.2f}]"
        else:
            lo = hi = delta = None
            has0 = False
            ci = "n/a"
        print(f"{n:>5} {str(div4):>5} {mean_n:>9.2f} {str(in_band):>8} {len(diffs):>6} "
              f"{(f'{delta:+.2f}' if delta is not None else 'n/a'):>9} {ci:>18} {str(has0):>9}")
        rows.append({"n": n, "episodes": len(per_n[n]), "mean_cm": mean_n,
                     "divisible_by_4": div4, "in_band": in_band, "pairs": len(diffs),
                     "delta_vs_256_cm": delta, "ci_low": lo, "ci_high": hi,
                     "ci_contains_zero": has0})
        if chosen is None and div4 and in_band and has0 and n != REFERENCE_N:
            chosen = n

    result = {"plateau_cm": plateau, "within_cm": WITHIN_CM, "reference_n": REFERENCE_N,
              "bootstrap_iters": BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
              "rows": rows, "nstar": chosen}

    if chosen is None:
        print("\nCANNOT APPLY THE RULE: no N below the reference satisfies all three "
              "conditions (divisible by 4, mean within the band, paired 95% interval "
              "containing zero). Reporting rather than relaxing the rule.", file=sys.stderr)
        if a.json:
            a.json.write_text(json.dumps(result, indent=2))
        return 2

    print(f"\nN* = {chosen}, chosen by the rule. M = N*/4 = {chosen // 4} for the cascade.")
    if a.json:
        a.json.write_text(json.dumps(result, indent=2))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
