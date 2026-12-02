"""Export a complete metric atlas for the bounded ObstacleReach scaling study."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .scaling_analysis import MODELS, SAMPLES, export, finite, group, read, wilson


COLORS = dict(zip(MODELS, ["#377eb8", "#4daf4a", "#984ea3", "#e41a1c"]))
N_COLORS = {16: "#377eb8", 64: "#ff7f00", 256: "#984ea3"}
CORE = ["success", "final_distance_m", "trial_wall_s", "planning_latency_total_s",
        "modules.predictor.tokens_per_second", "modules.predictor.peak_allocated_bytes"]


def display(key):
    title = key.replace("modules.", "").replace("decisions.", "").replace("estimated.", "Estimated ").replace("_", " ")
    if key.startswith("success") or key in {"env_success_any_step"}:
        return title, 100, "%"
    if key.endswith("_m") or key == "distance_by_step":
        return title.removesuffix(" m"), 100, "cm"
    if key.endswith("bytes"):
        return title.removesuffix(" bytes"), 1/(1024**3), "GiB"
    if key.endswith("flops"):
        return title, 1e-12, "TFLOP"
    if key.endswith("macs"):
        return title, 1e-12, "TMAC"
    if key.endswith("tokens_per_second"):
        return title, 1e-3, "thousand tokens/s"
    if key.endswith(("latency_mean_batch_s", "latency_amortized_sample_s")):
        return title.removesuffix(" s"), 1000, "ms"
    if key.endswith("_s"):
        return title.removesuffix(" s"), 1, "s"
    return title, 1, ""


def interval(values, binary=False):
    a = np.asarray(values, dtype=float)
    mean = float(a.mean())
    if binary:
        lo, hi = wilson(float(a.sum()), len(a))
    elif len(a) < 2:
        lo = hi = mean
    else:
        rng = np.random.default_rng(20261201)
        means = a[rng.integers(0, len(a), size=(2000, len(a)))].mean(1)
        lo, hi = np.quantile(means, [.025, .975])
    return mean, float(lo), float(hi)


def values(items, key):
    return [r["metrics"][key] for r in items if finite(r["metrics"].get(key))
            and (key != "planning_steps_to_success" or r["metrics"]["success"])]


def save(fig, destination, name, figures, description):
    for ext in ("png", "svg"):
        fig.savefig(destination / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    figures.append({"name": name, "description": description, "png": f"{name}.png", "svg": f"{name}.svg"})


def draw_metric(ax, groups, key, axis, models, parameters):
    title, scale, unit = display(key)
    binary = key.startswith("success") or key == "env_success_any_step"
    if axis == "samples":
        series = [(model.upper(), COLORS[model], [(n, groups.get((model, n), [])) for n in SAMPLES]) for model in models]
    else:
        series = [(f"N={n}", N_COLORS[n], [(parameters[model], groups.get((model, n), [])) for model in models]) for n in SAMPLES]
    found = False
    for label, color, points in series:
        xs, means, lower, upper = [], [], [], []
        for x, rows in points:
            v = values(rows, key)
            if not v:
                continue
            m, lo, hi = interval(v, binary)
            xs.append(x)
            means.append(m*scale)
            lower.append(lo*scale)
            upper.append(hi*scale)
        if xs:
            found = True
            ax.plot(xs, means, "o-", color=color, label=label, lw=1.6, markersize=4)
            ax.fill_between(xs, lower, upper, color=color, alpha=.13)
    if not found:
        ax.text(.5, .5, "Not measured", transform=ax.transAxes, ha="center")
    ax.set_xscale("log")
    if axis == "samples":
        ax.set_xticks(SAMPLES, [str(n) for n in SAMPLES])
        ax.set_xlabel("CEM candidates per iteration")
    else:
        ax.set_xticks([parameters[m] for m in models], [m.upper() for m in models])
        ax.set_xlabel("Predictor size (actual parameter count; log axis)")
    if binary:
        ax.set_ylim(-2, 102)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(unit)
    ax.grid(alpha=.2)


def atlas(rows, catalog, weight, destination, figures, models, seeds, tag):
    groups = group(rows, weight, seeds, models)
    parameters = {m: next((r["predictor_parameters"] for r in rows if r["model"] == m),
                          {"100m": 1e8, "300m": 3e8, "1b": 1e9, "4b": 4e9}[m]) for m in models}
    keys = [k for k, v in catalog.items() if v["plottable"]]
    remaining = [k for k in keys if k not in CORE]
    pages = [("performance", [k for k in CORE if k in keys])]
    pages += [(f"metrics_{i//8+1:02d}", remaining[i:i+8]) for i in range(0, len(remaining), 8)]
    for axis in ("samples", "models"):
        for page, subset in pages:
            if not subset:
                continue
            nr = (len(subset)+1)//2
            fig, axes = plt.subplots(nr, 2, figsize=(12, 3.25*nr), squeeze=False)
            for ax, key in zip(axes.flat, subset):
                draw_metric(ax, groups, key, axis, models, parameters)
            for ax in list(axes.flat)[len(subset):]:
                ax.set_visible(False)
            handles, labels = [], []
            for ax in axes.flat:
                h, l = ax.get_legend_handles_labels()
                if h:
                    handles, labels = h, l
                    break
            fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5, .97))
            fig.suptitle(f"{tag}: wrist weight {weight:.0%}; fixed seeds {min(seeds)}–{max(seeds)}", fontsize=12, y=1.01)
            fig.tight_layout(rect=(0, 0, 1, .95))
            save(fig, destination, f"{tag}_{axis}_{page}", figures,
                 "Episode means; Wilson95% intervals for success, seed-bootstrap95% intervals otherwise. Exact observation counts are in the tables.")


def curves(rows, sequences, weight, destination, figures):
    groups = group(rows, weight, range(10, 13), MODELS)
    keys = sorted(set().union(*(v.keys() for v in sequences.values()))) if sequences else []
    for number, key in enumerate(keys):
        title, scale, unit = display(key)
        if not any(any(finite(v) for v in seq.get(key, []) or []) for seq in sequences.values()):
            continue
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), squeeze=False)
        plotted = False
        for ax, n in zip(axes.flat, SAMPLES):
            for model in MODELS:
                arrays = [sequences[r["source"]].get(key) for r in groups.get((model, n), [])]
                arrays = [a for a in arrays if a and len(a) == 8 and all(finite(v) for v in a)]
                if not arrays:
                    continue
                a = np.asarray(arrays)*scale
                rng = np.random.default_rng(20261201)
                boot = a[rng.integers(0, len(a), size=(1000, len(a)))].mean(1)
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
                x = np.arange(1, 9)
                ax.plot(x, a.mean(0), "o-", color=COLORS[model], label=model.upper(), markersize=3)
                ax.fill_between(x, lo, hi, color=COLORS[model], alpha=.12)
                plotted = True
            ax.set(title=f"N={n}", xlabel="Executed action / planning decision", ylabel=unit)
            ax.grid(alpha=.2)
            if key == "distance_by_step":
                ax.axhline(5, ls="--", color="black", alpha=.5)
        if plotted:
            handles, labels = [], []
            for ax in axes.flat:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    break
            fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.02))
            fig.suptitle(f"{title}: fixed paired seeds10–12, wrist {weight:.0%}", y=1.10)
            fig.tight_layout()
            save(fig, destination, f"steps_{number:02d}", figures, title)
        else:
            plt.close(fig)


def camera_plot(rows, root, destination, figures):
    baseline = []
    protocol_path = root / "reference_validation.json"
    validation = read(protocol_path) if protocol_path.exists() else {}
    historical = Path(validation.get("historical_source", "/nonexistent"))
    if validation.get("historical_camera_reference_accepted"):
        baseline = [read(historical/f"seed_{s}/trial_{s:05d}/metrics.json") for s in range(10, 20)]
    all_weights = sorted(set(r["wrist_weight"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    found = False
    for weight in all_weights:
        rr = [r for r in rows if r["model"] == "1b" and r["samples"] == 256 and r["wrist_weight"] == weight]
        by_seed = {r["seed"]: r["metrics"] for r in rr}
        if weight == 0 and baseline:
            by_seed = {r["seed"]: r for r in baseline}
        if not by_seed:
            continue
        seeds = sorted(by_seed)
        axes[0].plot(seeds, [100*by_seed[s]["final_distance_m"] for s in seeds], "o-", label=f"wrist {weight:.0%}")
        axes[1].plot(seeds, [by_seed[s]["trial_wall_s"] for s in seeds], "o-", label=f"wrist {weight:.0%}")
        found = True
    if found:
        axes[0].axhline(5, ls="--", color="black", label="5cm threshold")
        axes[0].set(ylabel="Final distance (cm)", title="Camera-weight ablation: 1B / N256")
        axes[1].set(ylabel="Episode wall time (s)", title="Camera-weight timing")
        for ax in axes:
            ax.set_xlabel("Task/planner seed")
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.tight_layout()
        save(fig, destination, "camera_ablation", figures, "Partial pilot weights and full confirmations have different seed counts; compare matching seeds.")
    else:
        plt.close(fig)


def validate_geometry(rows):
    references, records = {}, []
    ignored = {"model_size", "checkpoint_step", "samples", "elites", "batch_size", "view_weights",
               "seed", "output", "models_dir"}
    config_ref = None
    for r in rows:
        trial = Path(r["source"])
        c = read(trial.parent / "config.json")
        comparable = {k: v for k, v in c.items() if k not in ignored}
        if config_ref is None:
            config_ref = comparable
        if comparable != config_ref:
            raise ValueError(f"Unexpected configuration mismatch: {trial}")
        s = read(trial / "scene.json")
        target = {mode: {key: s[mode][key] for key in ("pose", "proprio_robocasa")} for mode in ("init", "goal")}
        if r["seed"] in references:
            for mode in target:
                for key in target[mode]:
                    np.testing.assert_allclose(target[mode][key], references[r["seed"]][mode][key], atol=1e-10, rtol=0)
        else:
            references[r["seed"]] = target
        records.append({"source": r["source"], "matched_start_goal_and_native_proprio": True})
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quick", action="store_true", help="only primary charts, for an in-progress preview")
    a = p.parse_args()
    rows, sequences, failures, table, catalog, selection = export(a.input, a.output)
    if not rows:
        raise SystemExit("No completed episodes yet")
    weight = selection["selected_wrist_weight"]
    figures = []
    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    use_catalog = {k: v for k, v in catalog.items() if k in CORE} if a.quick else catalog
    atlas(rows, use_catalog, weight, a.output, figures, MODELS, range(10, 13), "paired_three")
    atlas(rows, use_catalog, weight, a.output, figures, MODELS[:3], range(10, 20), "core_ten")
    camera_plot(rows, a.input, a.output, figures)
    if not a.quick:
        curves(rows, sequences, weight, a.output, figures)
    validation = validate_geometry(rows)
    (a.output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (a.output / "figures.json").write_text(json.dumps(figures, indent=2) + "\n")
    lines = ["# ObstacleReach wrist weighting and scaling", "",
             f"Selected wrist weight: **{weight:.0%}**. This report contains **{len(rows)} completed study episodes** across camera and scaling conditions.", "",
             "Development-set experiments on fixed original left-to-right CoffeeMachine geometry. All episodes execute eight actions; success is final distance≤5cm to the goal-image pose. No speculative decoding is used.", "",
             "| Model | CEM N | Success | Completed | Runtime failures | Mean final cm | Mean wall s | Mean planning s |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cell in table:
        m = cell["means"]
        fmt = lambda key, scale=1: f"{m[key]*scale:.2f}" if m.get(key) is not None else "—"
        lines.append(f"| {cell['model']} | {cell['samples']} | {cell['successes']}/{cell['completed']} | {cell['completed']} | {cell['runtime_failures']} | {fmt('final_distance_m',100)} | {fmt('trial_wall_s')} | {fmt('planning_latency_total_s')} |")
    lines += ["", "## Reading the plots", "",
              "- `paired_three_*` uses the prespecified common seeds10–12 across all model sizes. `core_ten_*` uses seeds10–19 for100M/300M/1B. Partial cells are shown only where measured; see observation counts in `cell_summary.json`.",
              "- Bands are descriptive95% Wilson intervals for success rates and seed-bootstrap intervals for episode means. Small, tuned development samples do not establish general scaling laws.",
              "- All recorded scalar metrics with numeric observations are in the metric atlases. Per-step distance, progress and decision/predictor metrics are in the step charts. Identifiers and missing fields are documented in `metric_catalog.json`.",
              "- Steps-to-success averages include only final-success episodes, matching the experiment summary. Other missing values are omitted with explicit observation counts. The host environment success flag is a backdrop-task diagnostic, not reach SR.",
              "- Peak memory plots show mean per-episode instrumented peaks; boundary averages are not time-weighted memory. Model sizes use actual predictor parameter counts on the x-axis. 4B uses batch8; others batch16.",
              "- FLOPs/MACs remain unmeasured in timing runs. Where available, separate SDPA/FLOPs-once profiles estimate arithmetic after verifying CEM call/token scaling; these are not Sage-kernel instruction counts and profile timings are not pooled into this table.",
              "- Released checkpoint training durations differ across model sizes. Sample changes also alter elite counts under the25% rule and the random stream.", "",
              "## Figures", ""]
    for f in figures:
        lines += [f"### {f['name']}", "", f["description"], "", f"![{f['name']}]({f['png']})", "", f"[SVG]({f['svg']})", ""]
    (a.output / "README.md").write_text("\n".join(lines))
    cards = "\n".join(f'<section><h2>{html.escape(f["name"])}</h2><p>{html.escape(f["description"])}</p><a href="{f["svg"]}"><img loading="lazy" src="{f["png"]}" style="max-width:100%"></a></section>' for f in figures)
    (a.output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>ObstacleReach scaling</title><style>body{max-width:1200px;margin:32px auto;font:16px system-ui;padding:0 24px}section{margin:40px 0}</style><h1>ObstacleReach scaling study</h1><p>See README.md and metric_catalog.json for definitions, sample counts and limitations.</p>'+cards)
    print(json.dumps({"completed_episodes": len(rows), "figures": len(figures), "output": str(a.output)}, indent=2))


if __name__ == "__main__":
    main()
