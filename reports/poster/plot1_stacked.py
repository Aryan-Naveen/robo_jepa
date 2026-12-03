"""Poster plot 1: reached rate (MI325X runs, 60 episodes per N) and planning time per decision (RTX 4090 board,
30 episodes per N) against the number of candidates N, 1B alone on ObstacleReach.
  python reports/poster/plot1.py outputs/e1_nstar.json reports/poster/board_4090_20261202.json reports/poster/plot1"""
import json, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#257de0", "#f28c4f"
OPERATING_N = 64


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


ours, board, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
reach = sorted((int(n), r["reached"], r["episodes"]) for n, r in ours["pooled"].items())
lat = sorted((r["n"], r["plan_s_decision"]) for r in board["e1"] if r["scope"] == "pooled" and r["plan_s_decision"])

plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(2, 1, figsize=(8, 8.4), sharex=True, gridspec_kw={"hspace": 0.16})
for ax in (a, b):
    ax.set_xscale("log", base=2)
    ax.grid(axis="y", color=GRID, linewidth=1); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    ax.axvline(OPERATING_N, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))

ns = [n for n, _, _ in reach]
pct = [100 * k / m for _, k, m in reach]
lo, hi = zip(*[wilson(k, m) for _, k, m in reach])
a.fill_between(ns, [100 * v for v in lo], [100 * v for v in hi], color=BLUE, alpha=0.14, linewidth=0)
a.plot(ns, pct, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
a.set_ylim(0, 100); a.set_ylabel("Episodes reached (%)")
a.set_title("Success stops improving at N = 64", loc="left", fontsize=17, fontweight="bold", pad=10)
k64, m64 = next((k, m) for n, k, m in reach if n == OPERATING_N)
a.annotate(f"{k64} of {m64}", (OPERATING_N, 100 * k64 / m64), textcoords="offset points", xytext=(-10, 12), ha="right")

ln, ls = zip(*lat)
b.plot(ln, ls, color=ORANGE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=1.5)
b.set_ylim(0, 20); b.set_ylabel("Planning time per decision (s)")
b.set_title("Planning time keeps doubling with N", loc="left", fontsize=17, fontweight="bold", pad=10)
for n in (OPERATING_N, 128, 256):
    b.annotate(f"{dict(lat)[n]:.1f} s", (n, dict(lat)[n]), textcoords="offset points", xytext=(-10, 8), ha="right")
b.set_xticks([2, 4, 8, 16, 32, 64, 128, 256]); b.set_xticklabels(["2", "4", "8", "16", "32", "64", "128", "256"])
b.minorticks_off(); b.set_xlabel("Candidates per planning iteration, N")
fig.text(0.125, 0.005, "1B alone, ObstacleReach. Top: 60 episodes per N, band is the 95% interval. Bottom: RTX 4090.",
         fontsize=11, color=MUTED)
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print("reached:", [(n, f"{k}/{m}") for n, k, m in reach]); print("4090 s/decision:", [(n, round(s, 2)) for n, s in lat])
