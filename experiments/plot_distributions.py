# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Figures for `experiments.distributions` (handoff 4.3: tensor distributions before and after each method).

    python -m experiments.plot_distributions outputs/e3/distributions/1b.json          # PNGs next to the JSON

  <name>_linear_inputs.png     per block: peak-to-RMS of each linear layer's input, as released / SmoothQuant / QuaRot
  <name>_linear_error.png      per block: the layer's simulated output error at W8A8 and W8A4
  <name>_token_histograms.png  how a token's entries are spread relative to its peak, middle block
  <name>_attention.png         the same for what the attention kernel receives (queries, keys, values)

One colour per method in a fixed order (the method is the entity), a legend on every figure, the method named at
the end of its line; the numbers behind every panel are in the JSON and the .md table next to it.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

COLORS = {"released": "#257de0", "smoothquant": "#f47230", "quarot": "#00b894"}  # validated categorical slots 1-3
NAMES = {"released": "as released", "smoothquant": "SmoothQuant", "quarot": "QuaRot"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = (("attn.q", "norm1 output → q, kv"), ("attn.proj", "attention output → proj"),
          ("mlp.fc1", "norm2 output → fc1"), ("mlp.fc2", "GELU output → fc2"))


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(which="both", colors=MUTED, labelsize=8, length=0)
    if xlabel == "block":
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)


def per_block(result, layer_kind, section, key):
    """[(block index, value)] for the layers of one kind, in depth order."""
    rows = []
    for name, layer in result["linear"].items():
        if layer["kind"] == layer_kind and "predictor_blocks." in name:
            rows.append((int(name.split("predictor_blocks.")[1].split(".")[0]), layer[section][key]))
    return sorted(rows)


def legend(fig, methods):
    handles = [plt.Line2D([], [], color=COLORS[m], linewidth=2, label=NAMES[m]) for m in methods]
    fig.legend(handles=handles, loc="upper right", ncol=len(methods), frameon=False, fontsize=9, labelcolor=TEXT)


def lines(ax, results, layer_kind, section, key, log=False, label_ends=True):
    ends = []
    for method, result in results.items():
        rows = per_block(result, layer_kind, section, key)
        if not rows:
            continue
        x, y = zip(*rows)
        ax.plot(x, y, color=COLORS[method], linewidth=2, solid_capstyle="round", solid_joinstyle="round")
        ends.append((x[-1], y[-1]))
    if log:
        ax.set_yscale("log")
    ax.margins(x=0.12)
    if label_ends:
        end_labels(ax, ends)


def spread(positions, gap):
    """Positions (ascending) pushed apart to at least `gap`, moved as little as possible around their centre."""
    out = list(positions)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    shift = (sum(positions) - sum(out)) / max(len(out), 1)
    return [v + shift for v in out]


def end_labels(ax, ends, gap_points=9.0):
    """The last value of each line beside its end; labels that would collide are moved apart vertically."""
    ax.figure.canvas.draw()  # final limits, so data -> pixels is right
    ends = sorted(ends, key=lambda e: e[1])
    pixels = [ax.transData.transform(e)[1] for e in ends]
    scale = ax.figure.dpi / 72.0
    for (x, y), at, moved in zip(ends, pixels, spread(pixels, gap_points * scale)):
        ax.annotate(f"{y:.3g}", (x, y), xytext=(4, (moved - at) / scale), textcoords="offset points", fontsize=8,
                    color=TEXT, va="center")


def linear_inputs(results, out, title):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(14, 3.6), sharex=True)
    for ax, (layer_kind, label) in zip(axes, PANELS):
        lines(ax, results, layer_kind, "input", "peak_to_rms", label_ends=False)
        style(ax, label, "block", "peak / RMS of a token" if ax is axes[0] else None)
        ax.set_ylim(bottom=0)
    legend(fig, list(results))
    fig.suptitle(f"Linear-layer inputs, {title}: how far a token's largest entry stands above the rest",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ax, (layer_kind, _) in zip(axes, PANELS):  # after the layout is final
        end_labels(ax, [rows[-1] for rows in (per_block(r, layer_kind, "input", "peak_to_rms")
                                              for r in results.values()) if rows])
    fig.savefig(out, dpi=160)
    plt.close(fig)


def linear_error(results, out, title):
    fig, axes = plt.subplots(2, len(PANELS), figsize=(14, 6.4), sharex=True, sharey="row")  # one scale per bit width
    for row, bits in enumerate(("w8a8", "w8a4")):
        for ax, (layer_kind, label) in zip(axes[row], PANELS):
            lines(ax, results, layer_kind, "output_error", bits, label_ends=False)
            style(ax, f"{label} · {bits.upper()}", "block" if row else None,
                  "relative output error" if ax is axes[row][0] else None)
        top = max(v for kind_, _ in PANELS for r in results.values() for _, v in per_block(r, kind_, "output_error", bits))
        axes[row][0].set_ylim(0, top * 1.08)  # shared along the row; set once, after every panel has its lines
    legend(fig, list(results))
    fig.suptitle(f"Simulated quantization error of each linear layer on its own inputs, {title}",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def histogram(ax, samples, color):
    import numpy as np
    counts, edges = np.histogram(np.abs(np.asarray(samples)), bins=40, range=(0, 1))
    share = counts / max(counts.sum(), 1)
    ax.step(edges[:-1], share, where="post", color=color, linewidth=2)


def token_histograms(results, out, title):
    first = next(iter(results.values()))
    sampled = sorted({int(n.split("predictor_blocks.")[1].split(".")[0]) for n, layer in first["linear"].items()
                      if "samples_over_token_peak" in layer["input"]})
    block = sampled[len(sampled) // 2]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(14, 3.6), sharey=True)
    for ax, (layer_kind, label) in zip(axes, PANELS):
        for method, result in results.items():
            for name, layer in result["linear"].items():
                if layer["kind"] == layer_kind and f"predictor_blocks.{block}." in name:
                    histogram(ax, layer["input"]["samples_over_token_peak"], COLORS[method])
        ax.axvline(1 / 14, color=MUTED, linewidth=1)
        style(ax, label, "|entry| / token peak", "share of entries" if ax is axes[0] else None)
        ax.set_yscale("log")
    axes[0].annotate("below this line a 4-bit\ngrid rounds to zero", (1 / 14, 1), xycoords=("data", "axes fraction"),
                     xytext=(6, -4), textcoords="offset points", fontsize=8, color=MUTED, va="top")
    legend(fig, list(results))
    fig.suptitle(f"Linear-layer inputs of block {block}, {title}: where a token's entries sit relative to its peak",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def attention(results, out, title):
    names = ("queries", "keys", "values", "output")
    fig, axes = plt.subplots(1, len(names), figsize=(14, 3.6), sharey=True)
    for ax, name in zip(axes, names):
        for method, result in results.items():
            histogram(ax, result["attention"][name]["samples_over_token_peak"], COLORS[method])
        ax.axvline(1 / 14, color=MUTED, linewidth=1)
        style(ax, name, "|entry| / peak of its token and head", "share of entries" if ax is axes[0] else None)
        ax.set_yscale("log")
    legend(fig, list(results))
    fig.suptitle(f"What the attention kernel receives, {title} (queries and keys after norm and RoPE; after the "
                 f"Hadamard under QuaRot)", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None):
    path = Path((argv or sys.argv[1:])[0])
    data = json.loads(path.read_text())
    results = {m: data["results"][m] for m in COLORS if m in data["results"]}
    title = data["settings"].split(" · ")[0].upper() + " predictor"
    stem = path.with_suffix("")
    for suffix, draw in (("linear_inputs", linear_inputs), ("linear_error", linear_error),
                         ("token_histograms", token_histograms), ("attention", attention)):
        out = Path(f"{stem}_{suffix}.png")
        draw(results, out, title)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
