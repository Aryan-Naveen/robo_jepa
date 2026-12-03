"""Poster 3.1, alternative form: prediction error against time per 1B call for each W8A8 recipe (one point per recipe
and attention kernel). Same input as plot_a1.py.
  python reports/poster/plot_a1_scatter.py reports/poster/plot_a1_scatter reports/poster/a1_grid_4090_20261202.json"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, WHITE, BLUE, AQUA, GREY = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#ffffff", "#257de0", "#00b894", "#9a9da3"
out, rows = sys.argv[1], {}
for f in sys.argv[2:]:
    for r in json.load(open(f))["rows"]:
        rows.setdefault(r["variant"], r)
ref = rows["fp16"]
err = lambda k: 100 * (rows[k]["l1"] / ref["l1"] - 1)
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42, "axes.labelcolor": INK})
fig, ax = plt.subplots(figsize=(13, 5.6))
KEYS = ["fp16", "w8a8_fused", "w8a8_smooth", "w8a8_smoothboth", "quarot_w8a8_fused_offline", "quarot_w8a8_fused"]
for k in KEYS:
    a, b = rows[k], rows[k + "+sage"]
    ax.plot([b["step_ms"], a["step_ms"]], [err(k + "+sage"), err(k)], color=GRID, linewidth=3, zorder=1)
    big = k == "quarot_w8a8_fused"
    ax.scatter(a["step_ms"], err(k), s=520 if big else 300, color=GREY if k == "fp16" else BLUE, edgecolor=WHITE, linewidth=2.5, zorder=3)
    ax.scatter(b["step_ms"], err(k + "+sage"), s=520 if big else 300, color=AQUA, edgecolor=WHITE, linewidth=2.5, zorder=3)
t = lambda x, y, s, **kw: ax.text(x, y, s, fontsize=21, **kw)
t(ref["step_ms"] + 1.6, err("fp16") + 0.02, "fp16\n(not quantized)", va="center", ha="left", color=MUTED)
t(rows["w8a8_fused"]["step_ms"] + 1.8, err("w8a8_fused"), "W8A8, no transform: +1.79%", va="center", ha="left")
t(rows["w8a8_smooth"]["step_ms"] + 1.8, 0.80, "Diagonal offline, diagonal offline + online,\nHadamard offline: +0.48 to +0.51%", va="center", ha="left")
ax.annotate("", xy=(rows["w8a8_smooth"]["step_ms"] + 0.5, 0.56), xytext=(rows["w8a8_smooth"]["step_ms"] + 1.7, 0.70),
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=2))
q = rows["quarot_w8a8_fused"]
t(q["step_ms"] + 1.8, err("quarot_w8a8_fused") - 0.02, "Hadamard offline + online: +0.38%", va="center", ha="left", fontweight="bold")
ax.scatter([], [], s=260, color=BLUE, label="FlashAttention"); ax.scatter([], [], s=260, color=AQUA, label="SageAttention")
ax.legend(loc="upper right", fontsize=20, frameon=False, handletextpad=0.2, borderaxespad=0.2)
ax.set_xlim(219, 296); ax.set_ylim(-0.22, 2.05)
ax.set_xlabel("Time per 1B call (ms), RTX 4090", fontsize=22, labelpad=8); ax.set_ylabel("Prediction error (%)", fontsize=22, labelpad=8)
ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0]); ax.tick_params(labelsize=20, colors=MUTED, length=0)
ax.grid(axis="y", color=GRID, linewidth=1.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color(MUTED)
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
