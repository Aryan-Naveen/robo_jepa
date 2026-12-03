"""Poster B2: episodes reached in the long-horizon setting by a 22M run alone, by how it was trained, against the
released 1B alone on the same episodes (dashed line). Each bar is the mean over that condition's training runs (printed when the script runs).
  python reports/poster/plot_b2.py reports/poster/b2_outcomes.json reports/poster/plot_b2"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, SLATE, PINK, GREY = "#1f1f1f", "#6b6b6b", "#ffffff", "#39465a", "#ee7fac", "#c9cbd0"
data, out = json.load(open(sys.argv[1])), sys.argv[2]
arms = [a for a in data["arms"] if a.get("common", 0) >= 100]
pct = lambda a: 100 * a["reached"] / a["common"]
ref = next(a for a in arms if a["kind"] == "reference")
# The speculative-planning bar appears only once its arm covers all 200 episodes.
groups = [("Released 22M", [a for a in arms if a["kind"] == "released"], GREY),
          ("Released 22M + 1B", [a for a in arms if a["label"] == "Released 22M + 1B" and a["common"] == ref["common"]], GREY),
          ("Distilled from 1B", [a for a in arms if a["kind"] == "distilled"], PINK),
          ("Distilled from 300M", [a for a in arms if a["arm"].startswith("hfeat_hi_t300m")], PINK),
          ("Distilled from 50M", [a for a in arms if a["arm"].startswith("hfeat_hi_t50m")], PINK),
          ("Real frames, no teacher", [a for a in arms if a["kind"] == "no teacher"], PINK)]
groups = [g for g in groups if g[1]]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(11, 5.6))
for i, (name, runs, color) in enumerate(groups):
    y, vals = len(groups) - 1 - i, [pct(a) for a in runs]
    mean = sum(vals) / len(vals)
    ax.barh(y, mean, height=0.66, color=color, edgecolor=WHITE, linewidth=3, zorder=2)
    ax.text(-1.5, y, name, va="center", ha="right", fontsize=23)
    ax.text(mean + 1.5, y, f"{mean:.0f}%", va="center", ha="left", fontsize=23)
    print(f"{name}: mean {mean:.1f}% of {[a['common'] for a in runs]} episodes; runs {[round(v, 1) for v in vals]}")
r = pct(ref)
ax.axvline(r, color=SLATE, linewidth=3, linestyle=(0, (4, 2)), zorder=3, ymin=0.02, ymax=0.9)
ax.text(r, len(groups) - 0.38, f"Released 1B: {r:.0f}%", ha="center", va="bottom", fontsize=21, color=SLATE)
ax.set_xlim(-38, 86); ax.set_ylim(-0.6, len(groups) + 0.15); ax.axis("off")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print(f"Released 1B: {r:.1f}% of {ref['common']}")
