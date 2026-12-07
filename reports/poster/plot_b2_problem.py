"""Poster 4.2, first plot: the released 22M works as a drafter on short plans and fails on long ones. Episodes reached
by the 1B alone, the released 22M as drafter + 1B, and the released 22M alone, in the short-horizon setting (N = 64,
150 episodes; iso_outcomes.json) and the long-horizon setting (N = 128, 200 episodes; b2_outcomes.json).
Laid out in inches (x) so labels cannot collide.
  python reports/poster/plot_b2_problem.py reports/poster/iso_outcomes.json reports/poster/b2_outcomes.json reports/poster/plot_b2_problem"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, SLATE, GREY = "#1f1f1f", "#6b6b6b", "#ffffff", "#39465a", "#c9cbd0"
short, long_, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
short = short.get("arms", short)
s = lambda label: 100 * short[label]["reached"] / short[label]["episodes"]
l = {a["label"]: 100 * a["reached"] / a["common"] for a in long_["arms"] if a.get("common")}
ROWS = [("1B alone", s("1B alone, N = 64"), l["Released 1B"], SLATE, False),
        ("Released 22M as drafter + 1B", s("22M + 1B, N = 64"), l["Released 22M + 1B"], GREY, True),
        ("Released 22M alone", s("22M alone, N = 64"), l["Released 22M"], GREY, False)]
W, H = 15.5, 2.5
X = (5.75, 10.75)            # where the bars of each panel start
PER = 3.55 / 80              # inches per percentage point
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(-0.55, len(ROWS) + 0.4); ax.axis("off")
for i, (name, a, b, color, subject) in enumerate(ROWS):
    y, w = len(ROWS) - 1 - i, "bold" if subject else "normal"
    ax.text(X[0] - 0.15, y, name, va="center", ha="right", fontsize=23, fontweight=w)
    for x0, v in zip(X, (a, b)):
        ax.barh(y, v * PER, left=x0, height=0.66, color=color, edgecolor=WHITE, linewidth=3)
        ax.text(x0 + v * PER + 0.12, y, f"{v:.0f}%", va="center", ha="left", fontsize=23, fontweight=w)
    print(name, round(a, 1), round(b, 1))
for x0, title in zip(X, ("Short horizon: 2 steps ahead", "Long horizon: 5 steps ahead")):
    ax.text(x0, len(ROWS) - 0.42, title, va="bottom", ha="left", fontsize=21, color=MUTED)
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
