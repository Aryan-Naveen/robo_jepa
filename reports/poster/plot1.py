"""Poster plot 1, one panel: reached rate (MI325X runs, 60 episodes per N; left axis) and planning time per decision
(RTX 4090 board; right axis) against the number of candidates N, 1B alone on ObstacleReach.
  python reports/poster/plot1.py outputs/e1_nstar.json reports/poster/board_4090_20261202.json reports/poster/plot1"""
import json, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#1757ac", "#c9521a"
LINE_BLUE, LINE_ORANGE, OPERATING_N = "#257de0", "#f28c4f", 64


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


ours, board, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
reach = sorted((int(n), r["reached"], r["episodes"]) for n, r in ours["pooled"].items())
lat = dict(sorted((r["n"], r["plan_s_decision"]) for r in board["e1"] if r["scope"] == "pooled" and r["plan_s_decision"]))

plt.rcParams.update({"font.size": 19, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, a = plt.subplots(figsize=(8.2, 5.6))
b = a.twinx()
a.set_xscale("log", base=2)
a.grid(axis="y", color=GRID, linewidth=1); a.set_axisbelow(True)
for ax in (a, b): ax.spines["top"].set_visible(False)
a.axvline(OPERATING_N, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))

ns = [n for n, _, _ in reach]
lo, hi = zip(*[wilson(k, m) for _, k, m in reach])
a.fill_between(ns, [100 * v for v in lo], [100 * v for v in hi], color=LINE_BLUE, alpha=0.13, linewidth=0)
a.plot(ns, [100 * k / m for _, k, m in reach], color=LINE_BLUE, linewidth=3.5, marker="o", markersize=10,
       markeredgecolor="white", markeredgewidth=1.5)
b.plot(list(lat), list(lat.values()), color=LINE_ORANGE, linewidth=3.5, marker="s", markersize=9.5,
       markeredgecolor="white", markeredgewidth=1.5)
# both axes have five equal steps, so the grid lines serve both
a.set_ylim(0, 100); a.set_yticks(range(0, 101, 20)); b.set_ylim(0, 20); b.set_yticks(range(0, 21, 4))
a.set_ylabel("Episodes reached (%)", color=BLUE); a.tick_params(axis="y", colors=BLUE)
b.set_ylabel("Planning time per decision (s)", color=ORANGE); b.tick_params(axis="y", colors=ORANGE)
a.spines["left"].set_color(BLUE); b.spines["right"].set_color(ORANGE); b.spines["left"].set_visible(False)
k64, m64 = next((k, m) for n, k, m in reach if n == OPERATING_N)
a.annotate(f"{k64} of {m64}", (OPERATING_N, 100 * k64 / m64), textcoords="offset points", xytext=(-12, 16),
           ha="right", color=BLUE)
for n, dx, dy, ha in ((OPERATING_N, 12, -16, "left"), (128, 12, -12, "left"), (256, -12, 2, "right")):
    b.annotate(f"{lat[n]:.1f} s", (n, lat[n]), textcoords="offset points", xytext=(dx, dy), ha=ha, color=ORANGE)
a.set_xticks([2, 4, 8, 16, 32, 64, 128, 256]); a.set_xticklabels(["2", "4", "8", "16", "32", "64", "128", "256"])
a.minorticks_off(); a.set_xlabel("Candidates per planning iteration, N")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
