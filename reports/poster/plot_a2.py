"""Poster A2: time per predictor call on the RTX 4090 at each level of the RoPE optimization (batch 16, the planner's
shape), for the 1B and for the 22M that the next section uses as the draft model. Each panel has its own scale.
  python reports/poster/plot_a2.py reports/poster/rope_4090_20261202.json reports/poster/plot_a2"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, GREY, ORANGE = "#1f1f1f", "#6b6b6b", "#ffffff", "#b9bcc2", "#f28c4f"
data, out = json.load(open(sys.argv[1])), sys.argv[2]
levels = [("Original", "off", GREY), ("Cached tables", "tables", ORANGE), ("+ fused rotation", "fused", ORANGE),
          ("+ rotated keys", "keys", ORANGE)]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(17, 3.9), gridspec_kw={"wspace": 0.04})   # side by side: full column width
for ax, (model, title) in zip(axes, (("1b", "1B predictor"), ("22m", "22M predictor (the draft model)"))):
    r = next(x for x in data["rows"] if (x["model"], x["shape"], x["batch"]) == (model, "2x2", 16))
    for i, (name, key, color) in enumerate(levels):
        y, v = len(levels) - 1 - i, r[key]
        ax.barh(y, v, height=0.72, color=color, edgecolor=WHITE, linewidth=3)
        ax.text(0.02 * r["off"], y, name, va="center", ha="left", fontsize=23, color=INK)
        num = f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms"
        label = num if key == "off" else f"{num}  (−{100 * (1 - v / r['off']):.0f}%)"
        ax.text(v + 0.015 * r["off"], y, label, va="center", ha="left", fontsize=23)
    ax.text(0, len(levels) - 0.42, title, va="bottom", ha="left", fontsize=24, color=MUTED)
    ax.set_xlim(0, r["off"] * 1.62); ax.set_ylim(-0.6, len(levels) + 0.25); ax.axis("off")
    print(model, {k: r[k] for k in ("off", "tables", "fused", "keys")})
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
