"""Poster final figure: episodes reached against planning time per decision on the RTX 4090.
Line: fp16 1B alone at N = 12..64 (reached: MI325X; times: 4090 board 30-episode means, N = 48 from one episode).
Points, all at N = 64 (reached: MI325X, 150 episodes; times: one 4090 episode each):
  A     W8A8 1B + RoPE optimization (QuaRot once its outcome arm exists, else SmoothQuant; RoPE is step-identical)
  B     distilled 22M + 1B (fp16, no RoPE optimization; time of the 22M + 1B episode, same architecture)
  A + B distilled 22M + QuaRot W8A8 1B + RoPE optimization (time of the 22M + QuaRot 1B + keys episode)
The gain at equal latency is the vertical gap between a point and the line.
  python reports/poster/plot_iso.py reports/poster/iso_outcomes.json reports/poster/board_4090_20261202.json \
      reports/poster/timing_4090_20261202.json reports/poster/plot_iso"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, MUTED, GRID, SLATE, BLUE, PINK, GOLD = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#39465a", "#257de0", "#ee7fac", "#f2a600"
arms = json.load(open(sys.argv[1])); arms = arms.get("arms", arms)
board, t, out = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))["episodes"], sys.argv[4]
pct = lambda name: 100 * arms[name]["reached"] / arms[name]["episodes"]
btime = {r["n"]: r["plan_s_decision"] for r in board["e1"] if r["scope"] == "pooled" and r["plan_s_decision"]}
if "1b_n0048" in t: btime[48] = t["1b_n0048"]["s_per_decision"]
curve = [(btime[n], pct(f"1B alone, N = {n}"), n, arms[f"1B alone, N = {n}"]["episodes"])
         for n in (12, 16, 20, 24, 32, 48, 64) if f"1B alone, N = {n}" in arms and n in btime]
cx, cy = [c[0] for c in curve], [c[1] for c in curve]
# A uses the chosen recipe (QuaRot) once its 1B-alone outcome arm is complete; until then the SmoothQuant one.
QR = arms.get("W8A8 QuaRot 1B alone, N = 64", {})
A = (("1bquarot_n0064_rope_keys", "W8A8 QuaRot 1B alone, N = 64") if QR.get("episodes") == 150 and "1bquarot_n0064_rope_keys" in t
     else ("1bint8_n0064_rope_keys", "W8A8 1B alone, N = 64"))
points = [("Cheaper calls (Section 3)", A[0], A[1], BLUE, "s", (-10, 2), "right"),
          ("Fewer calls (Section 4)", "22m_1b_n0064", "distilled 22M + 1B, N = 64", PINK, "o", (10, -4), "left"),
          ("Both: final stack", "22m_1bquarot_n0064_rope_keys", "distilled 22M + W8A8 QuaRot 1B, N = 64", GOLD, "D", (-10, -4), "right")]
print("A point uses:", A)

plt.rcParams.update({"font.size": 19, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(9.4, 6.4))
ax.grid(axis="y", color=GRID, linewidth=1); ax.set_axisbelow(True)
for side in ("top", "right"): ax.spines[side].set_visible(False)
ax.plot(cx, cy, color=SLATE, linewidth=3.5, marker="o", markersize=10, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
for x, y, n, _ in curve:
    if n in (20, 24): continue
    ax.annotate(f"N = {n}", (x, y), textcoords="offset points", xytext=(0, 12) if n == 64 else (10, -22),
                ha="center" if n == 64 else "left", fontsize=16, color=MUTED)
for label, tk, ak, color, marker, off, ha in points:
    x, y = t[tk]["s_per_decision"], pct(ak)
    base = float(np.interp(x, cx, cy))
    ax.plot([x, x], [base, y], color=color, linewidth=2.5, linestyle=(0, (3, 2)), zorder=2)
    ax.plot([x], [y], marker=marker, markersize=15, color=color, markeredgecolor="white", markeredgewidth=2, zorder=4, linestyle="none")
    ax.annotate(f"+{y - base:.0f}", (x, (y + base) / 2), textcoords="offset points", xytext=off, ha=ha, va="center", fontsize=20)
    print(f"{label}: {x:.2f} s, {y:.1f}% vs line {base:.1f}% -> +{y - base:.1f} points")
handles = [Line2D([], [], color=SLATE, linewidth=3.5, marker="o", markersize=10, markeredgecolor="white", label="1B alone, N = 12 to 64")]
handles += [Line2D([], [], color=c, marker=m, markersize=14, linestyle="none", markeredgecolor="white", label=f"{l}, N = 64")
            for l, _, _, c, m, _, _ in points]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=17, handletextpad=0.6, borderaxespad=0.2)
ax.set_xlim(0.6, 5.0); ax.set_ylim(28, 82)
ax.set_xlabel("Planning time per decision (s), RTX 4090"); ax.set_ylabel("Episodes reached (%)")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print("line:", [(round(a, 2), round(b, 1), n, e) for a, b, n, e in curve])
