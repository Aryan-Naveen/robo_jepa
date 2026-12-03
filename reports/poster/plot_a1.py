"""Poster A1: time per 1B call for each W8A8 recipe, with FlashAttention and with SageAttention, and the prediction
error of each recipe on 128 held-out DROID clips. Input: one or more `experiments bench` result files (rows with
variant, step_ms, l1); the fp16 row is the reference.
  python reports/poster/plot_a1.py reports/poster/plot_a1 <bench.json> [<bench.json> ...]"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, WHITE, BLUE, AQUA, GREY = "#1f1f1f", "#6b6b6b", "#ffffff", "#257de0", "#00b894", "#c9cbd0"
out, rows = sys.argv[1], {}
for f in sys.argv[2:]:
    for r in json.load(open(f))["rows"]:
        rows.setdefault(r["variant"], r)
RECIPES = [("fp16 (not quantized)", "fp16"), ("W8A8, no transform", "w8a8_fused"), ("Diagonal, offline", "w8a8_smooth"),
           ("Diagonal, offline + online", "w8a8_smoothboth"), ("Hadamard, offline", "quarot_w8a8_fused_offline"),
           ("Hadamard, offline + online", "quarot_w8a8_fused")]
ref = rows["fp16"]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(13, 6.6))
CHOSEN = "quarot_w8a8_fused"   # drawn in bold
top = max(r["step_ms"] for r in rows.values())
xe = top * 1.78  # x of the error column
for i, (name, key) in enumerate(RECIPES):
    y = len(RECIPES) - 1 - i
    for j, (suffix, color) in enumerate((("", BLUE), ("+sage", AQUA))):
        r = rows.get(key + suffix)
        if r is None: continue
        yy = y + 0.19 - 0.38 * j
        ax.barh(yy, r["step_ms"], height=0.36, color=GREY if key == "fp16" and not suffix else color, edgecolor=WHITE, linewidth=2)
        change = "" if r is ref else f"  ({100 * (r['step_ms'] / ref['step_ms'] - 1):+.1f}%)".replace("-", "−")
        ax.text(r["step_ms"] + top * 0.012, yy, f"{r['step_ms']:.0f} ms{change}", va="center", ha="left", fontsize=17,
                fontweight="bold" if key == CHOSEN else "normal")
    ax.text(-top * 0.02, y, name, va="center", ha="right", fontsize=22, fontweight="bold" if key == CHOSEN else "normal")
    r = rows.get(key)
    err = "reference" if key == "fp16" else f"+{100 * (r['l1'] / ref['l1'] - 1):.2f}%"
    ax.text(xe, y, err, va="center", ha="center", fontsize=22, color=MUTED if key == "fp16" else INK,
            fontweight="bold" if key == CHOSEN else "normal")
    print(name, {s or "flash": round(rows[key + s]["step_ms"], 1) for s in ("", "+sage") if key + s in rows}, err,
          {s or "flash": round(rows[key + s]["peak_mem_mb"] / 1024, 2) for s in ("", "+sage") if key + s in rows})
hy = len(RECIPES) - 0.42
ax.text(xe, hy, "Prediction error", va="bottom", ha="center", fontsize=20, color=MUTED)
ax.text(0, hy, "Time per 1B call", va="bottom", ha="left", fontsize=20, color=MUTED)
ly = -0.85
ax.barh(ly, top * 0.035, left=0, height=0.24, color=BLUE); ax.text(top * 0.05, ly, "FlashAttention", va="center", fontsize=19)
ax.barh(ly, top * 0.035, left=top * 0.66, height=0.24, color=AQUA); ax.text(top * 0.71, ly, "SageAttention", va="center", fontsize=19)
ax.set_xlim(-top * 0.62, top * 1.98); ax.set_ylim(-1.15, len(RECIPES) + 0.2); ax.axis("off")
fig.savefig(out + ".png", dpi=200, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight")
