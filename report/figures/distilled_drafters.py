"""Episodes reached at the long horizon by a 22M alone, by how it was trained, against the released 1B alone on the
same episodes (dashed line). Each bar is the mean over that condition's training runs (printed when the script
runs).
  python report/figures/distilled_drafters.py report/data/long_horizon_outcomes.json \
      report/figures/distilled_drafters"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, SLATE, PINK, GREY = "#1f1f1f", "#6b6b6b", "#ffffff", "#39465a", "#ee7fac", "#c9cbd0"
data, out = json.load(open(sys.argv[1])), sys.argv[2]
arms = [a for a in data["arms"] if a.get("common", 0) >= 100]
pct = lambda a: 100 * a["reached"] / a["common"]
ref = next(a for a in arms if a["kind"] == "reference")
# The released 22M as drafter + 1B is in plot_b2_problem.py (the first plot of 4.2).
groups = [("Released 22M alone", [a for a in arms if a["kind"] == "released"], GREY),
          ("Distilled from 1B", [a for a in arms if a["kind"] == "distilled"], PINK),
          ("Distilled from 300M", [a for a in arms if a["arm"].startswith("hfeat_hi_t300m")], PINK),
          ("Distilled from 50M", [a for a in arms if a["arm"].startswith("hfeat_hi_t50m")], PINK),
          ("Fine-tuned on the task, no teacher", [a for a in arms if a["kind"] == "no teacher"], PINK)]
groups = [g for g in groups if g[1]]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
GAP = 0.35
fig, ax = plt.subplots(figsize=(15.5, 4.4))
for i, (name, runs, color) in enumerate(groups):
    y, vals = len(groups) - 1 - i + (GAP if color == GREY else 0), [pct(a) for a in runs]
    mean = sum(vals) / len(vals)
    ax.barh(y, mean, height=0.66, color=color, edgecolor=WHITE, linewidth=3, zorder=2)
    ax.text(-1.5, y, name, va="center", ha="right", fontsize=23)
    ax.text(mean + 1.5, y, f"{mean:.0f}%", va="center", ha="left", fontsize=23)
    print(f"{name}: mean {mean:.1f}% of {[a['common'] for a in runs]} episodes; runs {[round(v, 1) for v in vals]}")
r = pct(ref)
ax.axvline(r, color=SLATE, linewidth=3, linestyle=(0, (4, 2)), zorder=3, ymin=0.02, ymax=0.91)
ax.text(r + 1.5, len(groups) - 1 + GAP, f"1B alone: {r:.0f}%", ha="left", va="center", fontsize=23, color=SLATE, fontweight="bold")
ax.text(0, len(groups) - 0.38 + GAP, "Long horizon: 5 steps ahead", ha="left", va="bottom", fontsize=21, color=MUTED)
ax.set_xlim(-40, 80); ax.set_ylim(-0.6, len(groups) + 0.15 + GAP); ax.axis("off")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print(f"Released 1B: {r:.1f}% of {ref['common']}")
