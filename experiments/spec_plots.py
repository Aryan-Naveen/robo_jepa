# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Figures for the speculative-decoding experiments, from their JSON results (matplotlib only, no torch).

    python -m experiments.spec_plots --cost results/spec_cost/cost.json --fidelity results/spec_fidelity/summary.json \
        --out results/figures

Colors: model sizes are an ordered family, so they share one blue ramp from light (small) to dark (large); the
draft choices in the fidelity plot are up to three unordered series and take the first three categorical slots.
Both sets pass the dataviz palette validator on a white surface (the ramp as an ordinal ramp, the three slots on
all pairs). Every line is also labeled at its end, and the report tabulates the same numbers.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIZE_RAMP = {"22m": "#84b9f3", "50m": "#519ced", "100m": "#257de0", "300m": "#1b64be", "1b": "#0e3d7e"}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
ORDER = ["22m", "50m", "100m", "300m", "1b"]
LABEL = {"22m": "22M", "50m": "50M", "100m": "100M", "300m": "300M", "1b": "1B"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "lines.markersize": 5.5, "legend.frameon": False, "legend.fontsize": 8,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def end_labels(ax, items, pad):
    """Label each line at its last point (x, y, text, color); nudge labels apart so they do not overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    x_text = max(i[0] for i in items) + pad
    placed = []
    for x, y, text, color in sorted(items, key=lambda i: i[1]):
        y_text = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
        placed.append(y_text)
        ax.annotate(text, (x, y), xytext=(x_text, y_text), color=INK, fontsize=8, va="center", annotation_clip=False)
        ax.plot([x], [y], marker="o", color=color, markersize=5.5, markeredgecolor="white", markeredgewidth=1.0,
                clip_on=False, zorder=5)


def reference(ax, y, text, below=True, right=False):
    """A reference level with its meaning written beside the line, on a white patch so data stays readable.
    `y` may be a (low, high) pair, drawn as a band."""
    lo, hi = (y, y) if isinstance(y, (int, float)) else y
    if hi > lo:
        ax.axhspan(lo, hi, color=MUTED, alpha=0.3, linewidth=0, zorder=1)
    else:
        ax.axhline(lo, color=MUTED, linewidth=1.0, zorder=1)
    ax.annotate(text, (ax.get_xlim()[1 if right else 0], lo if below else hi),
                xytext=(-4 if right else 4, -4 if below else 3), textcoords="offset points", color=MUTED,
                fontsize=7.5, va="top" if below else "bottom", ha="right" if right else "left",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85), zorder=2)


def cost_figure(cost, out, stat="_min"):
    """Parallel pass over K frames / K sequential steps, by model size, at the planner's batch and at batch 1."""
    rows = {(r["size"], r["batch"]): r for r in cost["rows"] if "forward_ms" in r}
    batches = sorted({b for _, b in rows})
    show = [b for b in (max(batches), min(batches))]
    fig, axes = plt.subplots(1, len(show), figsize=(7.0, 2.9), sharey=True)
    for ax, batch in zip(axes, show):
        for size in ORDER:
            r = rows.get((size, batch))
            if not r:
                continue
            fwd, par = r["forward_ms" + stat], {int(k): v for k, v in r["parallel_ms" + stat].items()}
            ks = [k for k in sorted(par) if k <= len(fwd)]
            ratio = [par[k] / sum(fwd[:k]) for k in ks]
            ax.plot(ks, ratio, color=SIZE_RAMP[size], label=LABEL[size])
        ax.set_title(f"Batch {batch}" + (" (planner setting)" if batch == 16 else ""))
        ax.set_xlabel("frames verified in one pass, K")
        ax.set_xlim(1, max(ks))
        ax.set_ylim(0, max(1.6, ax.get_ylim()[1]))
        ax.axhline(1.0, color=MUTED, linewidth=1.0, zorder=1)
    axes[0].set_ylabel("parallel pass ÷ K sequential steps\n(below 1: verifying in parallel is cheaper)")
    axes[0].legend(title="predictor", title_fontsize=8, loc="upper left", ncols=5, columnspacing=1.0, handlelength=1.2,
                   bbox_to_anchor=(0.0, -0.22))
    fig.savefig(out / "cost_ratio.pdf")
    fig.savefig(out / "cost_ratio.png", dpi=200)
    plt.close(fig)


def speedup_figure(cost, out, target="1b", stat="_min", k=4):
    """Best-case speedup of frame-level draft-verify (drafts of k frames, every frame accepted) against batch size."""
    rows = {(r["size"], r["batch"]): r for r in cost["rows"] if "forward_ms" in r}
    batches = sorted({b for _, b in rows})
    drafts = [s for s in ("22m", "50m", "100m") if any((s, b) in rows for b in batches)]
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    labels = []
    for draft, color in zip(drafts, CATEGORICAL):
        ys = []
        for b in batches:
            d, t = rows.get((draft, b)), rows.get((target, b))
            best = None
            if d and t and str(k) in t["parallel_ms" + stat]:
                best = sum(t["forward_ms" + stat][:k]) / (sum(d["forward_ms" + stat][:k]) + t["parallel_ms" + stat][str(k)])
            ys.append(best)
        xs = [i for i, y in enumerate(ys) if y is not None]
        ax.plot(xs, [ys[i] for i in xs], color=color, marker="o", markeredgecolor="white", markeredgewidth=1.0,
                label=f"{LABEL[draft]} draft")
        if xs:
            labels.append((xs[-1], ys[xs[-1]], f"{LABEL[draft]} draft", color))
    ax.set_xticks(range(len(batches)), [str(b) for b in batches])
    ax.set_xlabel("candidates per predictor call (batch size)")
    ax.set_ylabel(f"best-case speedup over {LABEL[target]} alone")
    ax.set_title(f"Frame-level draft–verify, K = {k}, every frame accepted")
    ax.set_ylim(0, max(1.6, ax.get_ylim()[1]))
    ax.set_xlim(-0.2, len(batches) - 1)
    reference(ax, 1.0, "no speedup")
    end_labels(ax, labels, 0.12)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), ncols=3, columnspacing=1.0, handlelength=1.2)
    fig.savefig(out / "best_case_speedup.pdf")
    fig.savefig(out / "best_case_speedup.png", dpi=200)
    plt.close(fig)


def fidelity_figure(summary, out, target="1b", candidates=64, bar=0.9):
    """Candidate-level speculation: elites kept against cost, one line per draft, one point per M."""
    steps = sorted({int(k.rsplit("@", 1)[1]) for k in summary["pairs"]})
    fig, axes = plt.subplots(1, len(steps), figsize=(7.0, 3.0), sharey=True)
    axes = [axes] if len(steps) == 1 else list(axes)
    # where each series is named: beside its first point, on the side that is free of the other lines
    name_at = {"22m": dict(xytext=(-7, 0), ha="right", va="center"), "50m": dict(xytext=(2, -9), ha="center", va="top"),
               "100m": dict(xytext=(8, -1), ha="left", va="center")}
    for ax, s in zip(axes, steps):
        ax.set_ylim(0, 1.05)
        ax.set_xlim(0, 1.0)
        reference(ax, bar, f"decision bar: {bar:.0%} kept", below=False)
        for draft, color in zip(("22m", "50m", "100m"), CATEGORICAL):
            e = summary["pairs"].get(f"{draft}>{target}@{s}")
            if not e:
                continue
            ms = [m for m in (4, 8, 16, 32) if f"recall@{m}" in e]
            xs = [e["cost_ratio"] + m / candidates for m in ms]
            ys = [e[f"recall@{m}"] for m in ms]
            ax.plot(xs, ys, color=color, marker="o", markeredgecolor="white", markeredgewidth=1.0,
                    label=f"{LABEL[draft]} draft", zorder=4)
            ax.annotate(LABEL[draft], (xs[0], ys[0]), textcoords="offset points", fontsize=8, color=INK, **name_at[draft])
            if draft == "100m":  # the rightmost line: the space to its lower right is empty
                for x, y, m in list(zip(xs, ys, ms))[1:]:
                    ax.annotate(f"M = {m}", (x, y), xytext=(7, -8), textcoords="offset points", ha="left", va="center",
                                fontsize=7.5, color=MUTED)
        ax.set_title(f"Goal {s} steps ahead")
        ax.set_xlabel(f"planning cost ÷ {LABEL[target]} alone")
    axes[0].set_ylabel(f"share of {LABEL[target]}'s top 4 kept")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncols=3, columnspacing=1.2, handlelength=1.8)
    fig.savefig(out / "fidelity_frontier.pdf")
    fig.savefig(out / "fidelity_frontier.png", dpi=200)
    plt.close(fig)


def sim_agreement_figure(sim, out, target="1b", min_n=6, fidelity=None):
    """Inside the simulator: how a draft's ranking of a CEM population agrees with the target's, by CEM iteration.
    Reads the per-iteration records that `--spec shadow` runs write to <trial>/spec.json. With the fidelity
    summary, the same drafts' levels on the DROID clips are drawn for comparison."""
    rows = {}  # a run that logs several drafts names the draft in each record, older runs in their directory
    for d in sorted(sim.glob(f"shadow_*_{target}_*")):
        for f in sorted(d.glob("s*/trial_*/spec.json")):
            for x in json.loads(f.read_text())["decisions"]:
                for e in x.get("shadow", []):
                    rows.setdefault(e.get("draft") or d.name.split("_")[1], []).append(
                        dict(e, run=d.name, population=(f.parent.parent.name, x["decision"], e["iteration"])))
    series = {}
    for draft, records in rows.items():
        # once drafts have been logged together (shadow_multi_*), compare them on those populations only; an
        # episode repeats exactly on one machine, so a population seen in two runs counts once
        together = [r for r in records if r["run"].startswith("shadow_multi")]
        by_it = {}
        for r in {r["population"]: r for r in reversed(together or records)}.values():
            by_it.setdefault(r["iteration"], []).append(r)
        its = [i for i in sorted(by_it) if len(by_it[i]) >= min_n]
        if its:
            series[draft] = (its, by_it)
    if not series:
        return False
    # per draft, as in the frontier figure; the last is the target quantized to int8 (`--spec-shadow-quant`)
    names = {"22m": "22M", "50m": "50M", "100m": "100M", "300m": "300M", f"{target}-int8": f"{LABEL[target]} int8"}
    droid_key = {**{d: d for d in names}, f"{target}-int8": f"{target}:w8a8_smooth+sage"}
    colors = dict(zip(names, CATEGORICAL))
    panels = (("spearman", "Rank correlation with 1B", (-0.2, 1.05), 0.0, "a random ranking"),
              ("recall@32", "1B's elites inside the draft's best 32", (0.0, 1.05), 0.5, "a random half"))
    shown = [d for d in names if d in series]
    droid = [e for e in ((fidelity or {}).get("pairs", {}).get(f"{droid_key[d]}>{target}@10") for d in shown) if e]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    fig.subplots_adjust(wspace=0.28)
    for ax, (key, title, ylim, chance, chance_label) in zip(axes, panels):
        ax.set_ylim(*ylim)
        ax.set_xlim(0.5, 11.7)
        reference(ax, chance, chance_label, below=True)
        if droid:
            levels = [e[key] for e in droid]
            reference(ax, (min(levels), max(levels)),
                      "on the DROID clips", below=True, right=True)
        labels = []
        for draft in shown:
            its, by_it = series[draft]
            ys = [sum(r[key] for r in by_it[i]) / len(by_it[i]) for i in its]
            xs = [i + 1 for i in its]
            ax.plot(xs, ys, color=colors[draft], marker="o", markeredgecolor="white", markeredgewidth=1.0,
                    label=f"{names[draft]} draft" if draft in LABEL else names[draft], zorder=4)
            labels.append((xs[-1], ys[-1], names[draft], colors[draft]))
        end_labels(ax, labels, 0.25)
        ax.set_title(title)
        ax.set_xlabel("CEM iteration within a decision")
        ax.set_xticks(range(1, 11))
    if len(series) > 1:
        axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.2), ncols=5, columnspacing=1.0, handlelength=1.6)
    fig.savefig(out / "sim_agreement.pdf")
    fig.savefig(out / "sim_agreement.png", dpi=200)
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cost", type=Path)
    p.add_argument("--fidelity", type=Path, help="summary.json written by `spec_fidelity report`")
    p.add_argument("--sim", type=Path, help="directory holding shadow_<draft>_<target>_* runs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cost and a.cost.exists():
        cost = json.loads(a.cost.read_text())
        cost_figure(cost, a.out)
        speedup_figure(cost, a.out)
    if a.fidelity and a.fidelity.exists():
        fidelity_figure(json.loads(a.fidelity.read_text()), a.out)
    if a.sim and a.sim.exists():
        fid = json.loads(a.fidelity.read_text()) if a.fidelity and a.fidelity.exists() else None
        sim_agreement_figure(a.sim, a.out, fidelity=fid)
    print(f"figures in {a.out}: {sorted(f.name for f in a.out.glob('*.pdf'))}")


if __name__ == "__main__":
    main()
