# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""What each run-time ("online") step of a W8A8 variant costs (`python -m experiments.online_cost`).

The predictor step is timed as the variant runs it (the planner-shaped rollout of `experiments bench`), then again
with one run-time step replaced by a no-op of the right shape and dtype: the knock-out method of
experiments/profile_ops.py. The difference is that step's cost. The outputs of the knocked-out runs are wrong; only
their time is used.

  hadamard          the Hadamard at the input of the MLP's down projection (quarot.MixThenLinear)
  activation_signs  that transform's sign flips, and a run-time SmoothQuant scale stacked under it, fused into the
                    activation (quarot.ScaledActivation)
  head_mix          the product across heads on the attention output, in front of attn.proj
  token_rotation    the residual-stream rotation of the action / state tokens (quarot.RotatedOutput)
  scale             run-time SmoothQuant's per-channel scale inside the int8 quantizer graph (quant: in_scale)
  all               every step above at once: what is left is the cost of the variant's int8 linears alone

    python -m experiments.online_cost --variants fp16 w8a8_smooth w8a8_smoothboth quarot_w8a8_fused_offline \\
        quarot_w8a8_fused_online quarot_w8a8_fused --out outputs/e3/online_cost/1b_ctx2_h2_b16.json
"""

import argparse
import gc
import json
from pathlib import Path

import torch

STEPS = ("hadamard", "activation_signs", "head_mix", "token_rotation", "scale")


def _found(model):
    from . import quant, quarot
    blocks = list(model.predictor_blocks)
    return {
        "hadamard": [m for m in model.modules() if isinstance(m, quarot.MixThenLinear)],
        "activation_signs": [b.mlp.act for b in blocks
                             if isinstance(getattr(b.mlp, "act", None), quarot.ScaledActivation)],
        "head_mix": [b.attn._quarot for b in blocks
                     if getattr(b.attn, "_quarot", None) and b.attn._quarot.get("head_mix") is not None],
        "token_rotation": [n for n, m in model.named_children() if isinstance(m, quarot.RotatedOutput)],
        "scale": [m for m in model.modules()
                  if isinstance(m, quant.W8A8FusedLinear) and m.input_scale is not None]}


def steps(model):
    """The run-time steps this model executes, in the order of STEPS."""
    found = _found(model)
    return [s for s in STEPS if found[s]]


def knockout(model, step):
    """Replace one run-time step (or "all") by a no-op with the right output shape. Returns the undo function."""
    if step == "all":
        undos = [knockout(model, s) for s in steps(model)]
        return lambda: [u() for u in reversed(undos)] and None
    found = _found(model)[step]
    if not found:
        raise ValueError(f"this model runs no {step!r} step; it has {steps(model)}")
    if step in ("hadamard", "activation_signs"):  # switches of the modules: they hold wherever the step runs
        flag = "skip_transform" if step == "hadamard" else "skip_signs"
        for m in found:
            setattr(m, flag, True)
        return lambda: [setattr(m, flag, False) for m in found] and None
    if step == "head_mix":
        kept = [cfg["head_mix"] for cfg in found]
        for cfg in found:
            cfg["head_mix"] = None
        return lambda: [cfg.__setitem__("head_mix", mix) for cfg, mix in zip(found, kept)] and None
    if step == "token_rotation":
        kept = [getattr(model, name) for name in found]
        for name, module in zip(found, kept):
            setattr(model, name, module.inner)
        return lambda: [setattr(model, name, module) for name, module in zip(found, kept)] and None
    kept = [m.input_scale for m in found]  # scale
    for m in found:
        m.input_scale = None
    return lambda: [setattr(m, "input_scale", scale) for m, scale in zip(found, kept)] and None


def _median(values):
    values = sorted(values)
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2


def measure(model, clock, repeats=3):
    """Step time as the model runs and with each run-time step knocked out ("all": every one), each configuration
    timed `repeats` times in turn (plain, without the first, ..., plain, ...) so that a slow drift of the machine
    does not show up as the cost of a step. `clock()` returns ms per step. Medians and [min, max]."""
    names = steps(model)
    configs = [None] + names + (["all"] if len(names) > 1 else [])
    times = {c: [] for c in configs}
    for _ in range(repeats):
        for config in configs:
            undo = knockout(model, config) if config else None
            try:
                times[config].append(clock())
            finally:
                if undo:
                    undo()
    stat = lambda v: {"ms": _median(v), "range": [min(v), max(v)], "all": v}  # noqa: E731
    return {"steps": names, "plain": stat(times[None]), "without": {c: stat(times[c]) for c in configs if c}}


def table(rows):
    lines = ["| variant | ms / step (range) | run-time steps | saving when each is removed |", "|---|---|---|---|"]
    for r in rows:
        if "unavailable" in r:
            lines.append(f"| {r['variant']} | unavailable: {r['unavailable']} | – | – |")
            continue
        cells = [f"{k} {r['step_ms'] - v['ms']:.1f} ms ({100 * (1 - v['ms'] / r['step_ms']):.1f}%) -> "
                 f"{v['ms']:.1f} ({v['range'][0]:.1f}-{v['range'][1]:.1f})" for k, v in r["without"].items()]
        lines.append(f"| {r['variant']} | {r['step_ms']:.1f} ({r['range'][0]:.1f}-{r['range'][1]:.1f}) | "
                     f"{', '.join(r['steps']) or 'none'} | {'; '.join(cells) or '–'} |")
    return "\n".join(lines)


def main(argv=None):
    from .runner import QUANT_MODES, STEPS as CHECKPOINT_STEPS, positive
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", choices=CHECKPOINT_STEPS, default="1b")
    p.add_argument("--variants", nargs="+", required=True, help="<quant>[+sage], as in `experiments bench`")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--batch-size", type=positive, default=16)
    p.add_argument("--ctx-frames", type=positive, default=2)
    p.add_argument("--horizon", type=positive, default=2)
    p.add_argument("--iters", type=positive, default=20, help="timed rollouts per measurement (median reported)")
    p.add_argument("--repeats", type=positive, default=5, help="measurements per configuration, interleaved")
    p.add_argument("--smooth-alpha", type=float, default=0.7)
    p.add_argument("--calib-stats", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="write <out> (JSON) and <out>.md")
    a = p.parse_args(argv)
    from . import bench, fast_planner, kernels, quarot
    fast_planner.apply()
    torch.set_grad_enabled(False)
    model_dir = (a.models_dir / f"wm-scaling-{a.model_size}-norms").expanduser().resolve()
    weights = f"cooldown_{a.model_size}_{CHECKPOINT_STEPS[a.model_size]}.pth.tar"
    calib = (a.calib_stats or bench.ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt").resolve()
    rows = []
    for name in a.variants:
        quant, sage = bench.parse_variant(name, QUANT_MODES)
        gone = bench.unavailable_row(name, quant, sage)
        if gone:
            rows.append(gone)
            print(gone, flush=True)
            continue
        for key in quarot.HADAMARD_STATS:
            quarot.HADAMARD_STATS[key] = 0
        wm, info = bench.load(model_dir, weights, quant, sage, a.smooth_alpha, calib)
        tm = wm.transition_model
        got = measure(tm, lambda: bench.speed(wm, a.batch_size, a.horizon, a.ctx_frames, a.iters)["step_ms"],
                      a.repeats)
        row = {"variant": name, "step_ms": got["plain"]["ms"], "range": got["plain"]["range"],
               "samples": got["plain"]["all"], "steps": got["steps"], "without": got["without"],
               "hadamard_impl": info.get("hadamard_impl"), "hadamard_impl_note": info.get("hadamard_impl_note")}
        if quant.startswith("quarot"):
            row["hadamard_used"] = quarot.hadamard_used()
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items()}, default=str), flush=True)
        del wm, tm
        gc.collect()
        torch.cuda.empty_cache()
        quarot.remove()
    settings = (f"{a.model_size} · batch {a.batch_size} · {a.ctx_frames} context frames · horizon {a.horizon} · "
                f"each configuration measured {a.repeats} times in turn (a measurement: median of {a.iters} "
                f"rollouts); median and range of those · {torch.cuda.get_device_name()}")
    md = f"{settings}\n\n{table(rows)}\n"
    print("\n" + md)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"settings": settings, "machine": kernels.describe(),
                                 "args": {k: str(v) for k, v in vars(a).items()}, "rows": rows}, indent=2))
    a.out.with_suffix(".md").write_text(md)
    print(f"wrote {a.out} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
