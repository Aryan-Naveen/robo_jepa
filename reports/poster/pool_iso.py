"""Pooled ObstacleReach outcomes for the poster's iso-latency plot, one JSON for every arm.

    python reports/poster/pool_iso.py reports/poster/iso_outcomes.json        (from the repo root, after envs/amd_env.sh)

An episode is (obstacle, seed, planner seed offset), as in experiments/studies/compare.py, whose loading, summary
and paired bootstrap are used unchanged. The full set is 150 episodes: three obstacles x (seeds 10-19 with planner
seed offsets 0 and 1000, plus seeds 20-49). Run families: e1 / e4 / e5 (seeds 10-19), e1r / e4r / e5r (the second
planner-noise draw), x and x2 (seeds 20-49; for N = 48, which has no e1 runs, x2 also holds seeds 10-19 as s10 and
their second draw as s10r). Planning seconds are the MI325X's and are kept only for reference; the
plot takes its times from the RTX 4090.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.studies.compare import load, paired, summary  # noqa: E402

OBSTACLES = ("CoffeeMachine", "Toaster", "Accessory")
FULL = {(o, s, off) for o in OBSTACLES for s, off in
        [(s, 0) for s in range(10, 50)] + [(s, 1000) for s in range(10, 20)]}
SWEEP = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 128, 256)


def alone(n):
    return [f"outputs/{f}/1b_*/n{n:04d}" for f in ("e1", "e1r")] + [f"outputs/{f}/1b_*/s*/n{n:04d}" for f in ("x", "x2")]


def at64(arm, bench, ext):
    return [f"outputs/{bench}/{arm}/n0064", f"outputs/{bench}r/{arm}/n0064", f"outputs/{ext}/{arm}/s*/n0064"]


ARMS = {f"1B alone, N = {n}": dict(n=n, planner="1b", quant="fp16", runs=alone(n)) for n in SWEEP}
ARMS.update({
    "22M + 1B, N = 64": dict(n=64, planner="22m+1b", quant="fp16", runs=at64("22m_1b_*", "e4", "x")),
    "50M + 1B, N = 64": dict(n=64, planner="50m+1b", quant="fp16", runs=at64("50m_1b_*", "e4", "x")),
    "22M alone, N = 64": dict(n=64, planner="22m", quant="fp16", runs=at64("22m_[CTA]*", "e4", "x")),
    "50M alone, N = 64": dict(n=64, planner="50m", quant="fp16", runs=at64("50m_[CTA]*", "e4", "x")),
    "W8A8 1B alone, N = 64": dict(n=64, planner="1b", quant="w8a8_smooth", runs=at64("1bint8_*", "e5", "x2"),
                                  reference="1B alone, N = 64"),
    "22M + W8A8 1B, N = 64": dict(n=64, planner="22m+1b", quant="w8a8_smooth", runs=at64("22m_1bint8_*", "e5", "x2"),
                                  reference="22M + 1B, N = 64"),
})
# The final stack's arms (logs/submit_iso3.sh). `feat` is the distilled 22M of the benchmark tables (outputs/distill/
# feat/final; d4 / d4r / dx fp16, d5 / d5r with the W8A8 1B). Family x3 holds whole arms (s10, s10r, s20, s30, s40),
# except feat_1bint8, where it adds seeds 20-49 to d5 / d5r. `also`: further paired comparisons (-> "paired_also").
X3 = "outputs/x3/{}/s*/n0064"
FP16, STACK = "1B alone, N = 64", ["distilled 22M + 1B, N = 64", "22M + W8A8 1B, N = 64"]
ARMS.update({
    "distilled 22M + 1B, N = 64": dict(n=64, planner="distilled22m+1b", quant="fp16", runs=at64("feat_1b_*", "d4", "dx"),
                                       reference=FP16),
    "distilled 22M alone, N = 64": dict(n=64, planner="distilled22m", quant="fp16", runs=at64("feat_[CTA]*", "d4", "dx"),
                                        reference=FP16),
    "W8A8 smoothboth 1B alone, N = 64": dict(n=64, planner="1b", quant="w8a8_smoothboth", runs=[X3.format("1bsb_*")],
                                             reference=FP16, also=["W8A8 1B alone, N = 64"]),
    "22M + W8A8 smoothboth 1B, N = 64": dict(n=64, planner="22m+1b", quant="w8a8_smoothboth",
                                             runs=[X3.format("22m_1bsb_*")], reference="22M + 1B, N = 64",
                                             also=["22M + W8A8 1B, N = 64"]),
    "distilled 22M + W8A8 1B, N = 64": dict(n=64, planner="distilled22m+1b", quant="w8a8_smooth",
                                            runs=at64("feat_1bint8_*", "d5", "x3"), reference=FP16, also=STACK),
    "distilled 22M + W8A8 smoothboth 1B, N = 64": dict(n=64, planner="distilled22m+1b", quant="w8a8_smoothboth",
                                                       runs=[X3.format("feat_1bsb_*")], reference=FP16, also=STACK),
    "distilled 22M + W8A8 QuaRot 1B, N = 64": dict(n=64, planner="distilled22m+1b", quant="quarot_w8a8_fused",
                                                   runs=[X3.format("feat_1bqr_*")], reference=FP16, also=STACK),
    "distilled 22M + W8A8 QuaRot offline 1B, N = 64": dict(n=64, planner="distilled22m+1b",
                                                           quant="quarot_w8a8_fused_offline",
                                                           runs=[X3.format("feat_1bqo_*")], reference=FP16, also=STACK),
    # logs/submit_iso4.sh: the QuaRot 1B without a draft, the same options as the smoothboth 1B alone.
    "W8A8 QuaRot 1B alone, N = 64": dict(n=64, planner="1b", quant="quarot_w8a8_fused", runs=[X3.format("1bqr_*")],
                                         reference=FP16, also=["W8A8 1B alone, N = 64"]),
})


def main(out):
    rows = {}
    for label, arm in ARMS.items():
        episodes = {}
        for pattern in arm["runs"]:
            episodes.update(load(pattern))
        rows[label] = episodes
    data = {}
    print("| arm | episodes | reached | mean cm | median cm | MI325X planning s / decision | paired difference (cm) "
          "| 95% interval | fewer reached | missing of the 150 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, arm in ARMS.items():
        episodes = rows[label]
        if not episodes:
            continue
        s = summary(episodes)
        missing = sorted(FULL - set(episodes))
        entry = {"n": arm["n"], "planner": arm["planner"], "quant": arm["quant"], "episodes": s["episodes"],
                 "reached": s["reached"], "mean_cm": s["mean_cm"], "median_cm": s["median_cm"],
                 "mi325x_planning_s_per_decision": s["planning_s_per_decision"],
                 "complete": not missing and set(episodes) == FULL, "missing": [list(e) for e in missing],
                 "runs": arm["runs"]}
        cells = ["", "", ""]
        if arm.get("reference"):
            p = paired(rows[arm["reference"]], episodes)
            entry["paired"] = {"reference": arm["reference"], **p}
            cells = [f"{p['mean']:+.2f} (n = {p['n']}) to {arm['reference']}", f"{p['lo']:+.2f} to {p['hi']:+.2f}",
                     str(p["reached_fewer"])]
        also = [{"reference": r, **paired(rows[r], episodes)} for r in arm.get("also", []) if rows.get(r)]
        if also:
            entry["paired_also"] = also
        data[label] = entry
        gone = "" if not missing else (f"{len(missing)}" if s["episodes"] <= 60 else f"{len(missing)}: {missing}")
        print(f"| {label} | {s['episodes']} | {s['reached']}/{s['episodes']} | {s['mean_cm']:.1f} | {s['median_cm']:.1f} "
              f"| {s['planning_s_per_decision']:.2f} | {cells[0]} | {cells[1]} | {cells[2]} | {gone} |")
    Path(out).write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
