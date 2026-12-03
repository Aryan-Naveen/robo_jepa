"""Poster B1: planning time per decision on the RTX 4090 at N = 64 for 1B alone, 22M + 1B and 22M alone, the cascade's
bar split into its 1B and 22M parts, with episodes reached (MI325X, 150 episodes) beside each bar.
  python reports/poster/plot_b1.py reports/poster/timing_4090_20261202.json reports/poster/iso_outcomes.json reports/poster/plot_b1"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, SLATE, PINK = "#1f1f1f", "#6b6b6b", "#ffffff", "#39465a", "#ee7fac"
t, out = json.load(open(sys.argv[1]))["episodes"], sys.argv[3]
REACHED = {"1b_n0064": 112, "22m_1b_n0064": 109, "22m_n0064": 90}  # of 150, reports/mi325x_20261202/tables/pooled_n0064.md
rows = [("1B alone", "1b_n0064"), ("22M + 1B", "22m_1b_n0064"), ("22M alone", "22m_n0064")]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(11, 4.4))
top = t["1b_n0064"]["s_per_decision"]
for i, (name, key) in enumerate(rows):
    y, e = len(rows) - 1 - i, t[key]
    total = e["s_per_decision"]
    if "draft_calls" in e:
        big, small = e["target_calls"] * e["target_ms"], e["draft_calls"] * e["draft_ms"]
        parts = [(total * big / (big + small), SLATE), (total * small / (big + small), PINK)]
    else:
        parts = [(total, SLATE if key.startswith("1b") else PINK)]
    x = 0.0
    for w, c in parts:
        ax.barh(y, w, left=x, height=0.66, color=c, edgecolor=WHITE, linewidth=3); x += w
    ax.text(-0.08, y, name, va="center", ha="right", fontsize=24)
    speed = "" if key == "1b_n0064" else f"  ({top / total:.1f}× faster)"
    ax.text(x + 0.08, y + 0.14, f"{total:.1f} s{speed}", va="center", ha="left", fontsize=24)
    ax.text(x + 0.08, y - 0.2, f"reached {REACHED[key]} of 150", va="center", ha="left", fontsize=20, color=MUTED)
ax.barh(-1.05, 0.22, left=0, height=0.3, color=SLATE); ax.text(0.3, -1.05, "1B calls", va="center", fontsize=20)
ax.barh(-1.05, 0.22, left=1.5, height=0.3, color=PINK); ax.text(1.8, -1.05, "22M calls", va="center", fontsize=20)
ax.set_xlim(-1.35, top * 1.42); ax.set_ylim(-1.4, len(rows) - 0.45); ax.axis("off")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
