"""Poster B2: pool the long-horizon arms (22M drafts run alone, and the released 22M + 1B cascade, N = 128) against the
released 1B alone on the same episodes. Writes reports/poster/b2_outcomes.json.   python reports/poster/pool_b2.py"""
import glob, json, random, statistics as st

def load(arm):
    rows = {}
    for d in ("hard", "hardx", "hardy"):
        for f in glob.glob(f"outputs/{d}/{arm}/s*/trial_*/metrics.json"):
            m = json.load(open(f)); rows[m["seed"]] = m
    return rows

ARMS = [("Released 1B", "1b_n0128", "reference"), ("Released 22M", "22m_n0128", "released"),
        ("Distilled from 1B, recipe 1, repeat 1", "hfeat_b16_s1_n0128", "distilled"),
        ("Distilled from 1B, recipe 1, repeat 2", "hfeat_b16_s2_n0128", "distilled"),
        ("Distilled from 1B, recipe 1, repeat 3", "hfeat_b16_s3_n0128", "distilled"),
        ("Distilled from 1B, recipe 2, repeat 1", "hfeat_hi_s1_n0128", "distilled"),
        ("Distilled from 1B, recipe 2, repeat 2", "hfeat_hi_s2_n0128", "distilled"),
        ("Distilled from 1B, recipe 2, repeat 3", "hfeat_hi_s3_n0128", "distilled"),
        ("Distilled from 300M", "hfeat_hi_t300m_n0128", "weaker teacher"),
        ("Distilled from 50M", "hfeat_hi_t50m_n0128", "weaker teacher"),
        ("Real frames, recipe 1", "hreal_b16_n0128", "no teacher"), ("Real frames, recipe 2", "hreal_hi_n0128", "no teacher"),
        # speculative planning with the released draft: 22M scores 128, the 1B re-scores 32. Kept last so that the
        # bootstrap draws of the arms above do not change.
        ("Released 22M + 1B", "22m_1b_n0128", "released cascade")]
ref, rng, out = {**load("1b_n0128_ctx"), **load("1b_n0128")}, random.Random(0), []  # seeds 0-29 were run with saved contexts
for label, arm, kind in ARMS:
    rows = ref if kind == "reference" else load(arm); common = sorted(set(rows) & set(ref))
    if not common:
        out.append({"label": label, "arm": arm, "kind": kind, "episodes": len(rows), "common": 0}); print(f"{label:40s} no common episodes ({len(rows)} own)"); continue
    d = [100 * (rows[e]["final_distance_m"] - ref[e]["final_distance_m"]) for e in common]
    boots = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(4000))
    r = {"label": label, "arm": arm, "kind": kind, "episodes": len(rows), "common": len(common),
         "reached": sum(bool(rows[e]["success"]) for e in common), "ref_reached": sum(bool(ref[e]["success"]) for e in common),
         "mean_cm": st.fmean(100 * rows[e]["final_distance_m"] for e in common), "diff_cm": st.fmean(d), "lo": boots[100], "hi": boots[3899]}
    out.append(r)
    print(f"{label:40s} own {r['episodes']:3d} | common {r['common']:3d}: reached {r['reached']:3d} ({100*r['reached']/r['common']:.0f}%) vs 1B {r['ref_reached']:3d} ({100*r['ref_reached']/r['common']:.0f}%) | {r['mean_cm']:.1f} cm | diff {r['diff_cm']:+.1f} ({r['lo']:+.1f} to {r['hi']:+.1f})")
json.dump({"reference_episodes": len(ref), "arms": out}, open("reports/poster/b2_outcomes.json", "w"), indent=1)
