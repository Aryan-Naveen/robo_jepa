"""Poster 3.1: what differs between the W8A8 recipes is the prediction error, so that is the bar; the time per 1B
call (8-bit linear layers and SageAttention, the approach of 3.1) is a column of numbers beside it;
the chosen recipe is banded.
Laid out in inches (x) so labels cannot collide.
  python reports/poster/plot_a1_error.py reports/poster/plot_a1_error reports/poster/a1_grid_4090_20261202.json"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, BLUE, GREY = "#1f1f1f", "#6b6b6b", "#ffffff", "#257de0", "#c9cbd0"
out, rows = sys.argv[1], {}
for f in sys.argv[2:]:
    for r in json.load(open(f))["rows"]:
        rows.setdefault(r["variant"], r)
ref = rows["fp16"]
RECIPES = [("No transform", "w8a8_fused"), ("Diagonal, offline", "w8a8_smooth"), ("Diagonal, offline + online", "w8a8_smoothboth"),
           ("Hadamard, offline", "quarot_w8a8_fused_offline"), ("Hadamard, offline + online", "quarot_w8a8_fused")]
CHOSEN = "quarot_w8a8_fused"
err = lambda k: 100 * (rows[k]["l1"] / ref["l1"] - 1)
top = max(err(k) for _, k in RECIPES)
# columns, in inches from the left edge
W, H = 15.0, 4.75
X_BAR, BAR, X_TIME, X_TAG = 5.2, 3.0, 11.5, 14.85     # bars start; longest bar; centre of the time column; right edge of the tag
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(-0.6, len(RECIPES) + 0.85); ax.axis("off")
for i, (name, key) in enumerate(RECIPES):
    y, e, w = len(RECIPES) - 1 - i, err(key), "bold" if key == CHOSEN else "normal"
    if key == CHOSEN:
        ax.axhspan(y - 0.46, y + 0.46, color="#e8f1fc", zorder=0)
        ax.text(X_TAG, y, "chosen", va="center", ha="right", fontsize=19, color="#1757ac", fontweight="bold")
    ax.barh(y, BAR * e / top, left=X_BAR, height=0.62, color=GREY if key == "w8a8_fused" else BLUE, edgecolor=WHITE, linewidth=2)
    ax.text(X_BAR - 0.15, y, name, va="center", ha="right", fontsize=23, fontweight=w)
    ax.text(X_BAR + BAR * e / top + 0.12, y, f"+{e:.2f}%", va="center", ha="left", fontsize=23, fontweight=w)
    s = rows[key + "+sage"]["step_ms"]
    ax.text(X_TIME, y, f"{s:.0f} ms  (−{100 * (1 - s / ref['step_ms']):.1f}%)", va="center", ha="center", fontsize=23, fontweight=w)
    print(name, round(e, 3), round(s, 1), round(100 * (1 - s / ref["step_ms"]), 1))
hy = len(RECIPES) - 0.45
ax.text(X_BAR, hy, "Added prediction error", va="bottom", ha="left", fontsize=22, fontweight="bold")
ax.text(X_TIME, hy + 0.42, "Time per 1B call", va="bottom", ha="center", fontsize=22, fontweight="bold")
ax.text(X_TIME, hy, f"(fp16: {ref['step_ms']:.0f} ms)", va="bottom", ha="center", fontsize=20, color=MUTED)
fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
