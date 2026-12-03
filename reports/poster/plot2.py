"""Poster plot 2: where the planning time goes on the RTX 4090 (1B alone, N = 64). Top bar: one episode split into
encoder, predictor and the planner's own work (board table e2). Bottom bar: one predictor call at batch 16 split by
operation (board table e3op, fp16 with SageAttention, the planner's default). Few words, large type: it is read
from a poster.
  python reports/poster/plot2.py reports/poster/board_4090_20261202.json reports/poster/plot2"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, BIG, SMALL = "#1f1f1f", "#6b6b6b", "#ffffff", 25, 22
board, out = json.load(open(sys.argv[1])), sys.argv[2]
e = next(r for r in board["e2"] if r["n"] == 64)
total = (e["enc_s"] + e["pred_s"]) / (1 - e["overhead_pct"] / 100)
top = [("Encoder", e["enc_s"], "#b9bcc2"), ("1B predictor", e["pred_s"], "#39465a"),
       ("Planner", total - e["enc_s"] - e["pred_s"], "#dcdde0")]
o = next(r for r in board["e3op"] if r["variant"] == "fp16, SageAttention" and r["batch"] == 16)
bottom = [("Linear layers", o["attn_linear_pct"] + o["mlp_linear_pct"], "#257de0"),
          ("Norms, other", o["norm_pct"] + o["elementwise_pct"] + o["kv_pct"] + o["other_pct"], "#b9bcc2"),
          ("RoPE", o["rope_pct"], "#f28c4f"), ("Attention", o["attn_kernel_pct"], "#00b894")]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 100); ax.set_ylim(-1.0, 3.3); ax.axis("off")
H, Y_TOP, Y_BOT = 1.05, 2.15, 0.0


def bar(y, parts, scale):
    x, edges = 0.0, {}
    for name, value, color in parts:
        w = 100 * value / scale
        ax.barh(y, w, left=x, height=H, color=color, edgecolor=WHITE, linewidth=3)
        edges[name] = (x, x + w, 100 * value / scale)
        if w > 15:
            ax.text(x + w / 2, y, f"{name}\n{w:.0f}%", ha="center", va="center", fontsize=BIG, linespacing=1.15,
                    color=WHITE if color in ("#39465a", "#257de0") else INK)
        x += w
    return edges


t = bar(Y_TOP, top, total)
ax.text(0, Y_TOP + H / 2 + 0.1, f"Encoder {t['Encoder'][2]:.0f}%", ha="left", va="bottom", fontsize=SMALL)
ax.text(100, Y_TOP + H / 2 + 0.1, "planning time, N = 64", ha="right", va="bottom", fontsize=SMALL, color=MUTED)
b = bar(Y_BOT, bottom, sum(v for _, v, _ in bottom))
ax.text(100, Y_BOT - H / 2 - 0.1, f"Attention {b['Attention'][2]:.0f}%", ha="right", va="top", fontsize=SMALL)
ax.text(0, Y_BOT - H / 2 - 0.1, "one predictor call", ha="left", va="top", fontsize=SMALL, color=MUTED)
p_lo, p_hi, _ = t["1B predictor"]
for (x0, x1) in ((p_lo, 0), (p_hi, 100)):
    ax.plot([x0, x1], [Y_TOP - H / 2, Y_BOT + H / 2], color=MUTED, linewidth=1.5, linestyle=(0, (4, 4)))
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
print("episode %:", {n: round(v[2], 1) for n, v in t.items()}, "| call %:", {n: round(v[2], 1) for n, v in b.items()})
