# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Tensor distributions before and after SmoothQuant and QuaRot (`python -m experiments.distributions`, handoff 4.3).

The unquantized predictor runs the DROID holdout eval (KV-cached 9-step rollouts, as in `experiments calibrate`)
three times: as released, after SmoothQuant's scaling, and after QuaRot's rotations. Neither transformation changes
the function; they change the tensors a quantizer would see. Recorded while it runs:

  linear path     for every linear layer: its input's per-channel absmax, the per-token peak-to-RMS ratio, the
                  kurtosis, and the share of entries a per-token 4-bit grid rounds to zero; the weight's per-column
                  and per-row absmax spread; and the layer's own relative output error with simulated W8A8 and
                  W8A4 arithmetic on those inputs (experiments/quant.py: FakeQuantLinear).
  attention path  what the attention kernel receives: queries and keys (after their norm and RoPE; after the
                  Hadamard under QuaRot), values, and its output; and the output's relative error when keys and
                  values are quantized to 8 and 4 bits per token and head (a quantized KV cache).
  end to end      rollout L1 per step is in `experiments bench --holdout` (l1_per_step).

"Peak-to-RMS" is max|x| / rms(x) of one token: a per-token quantizer spends its range on the peak, so the larger the
ratio the fewer levels the rest of the token gets. SageAttention and FlashAttention-3 FP8 errors need their kernels,
which do not run on ROCm (experiments/kernels.py).

    python -m experiments.distributions --model-size 1b --holdout-data data/droid --n-clips 32 \\
        --out outputs/e3/distributions/1b.json
"""

import argparse
import gc
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn as nn

from .quant import FakeQuantLinear, fake_quant_per_token

KINDS = ("attn.q", "attn.kv", "attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2", "mlp.fc3")
SAMPLE = 20000  # values kept per tensor for the histograms


class TensorStats:
    """Running statistics of the rows (tokens) of every tensor added; the last dimension is the channel."""

    def __init__(self, keep_samples=False):
        self.absmax = self.sumsq = None
        self.tokens = 0
        self.peak = self.m2 = self.m4 = self.zero = self.entries = 0.0
        self.samples = [] if keep_samples else None

    @torch.no_grad()
    def add(self, x):
        rows = x.detach().reshape(-1, x.shape[-1]).float()
        a = rows.abs()
        peak = a.amax(1)
        self.absmax = a.amax(0) if self.absmax is None else torch.maximum(self.absmax, a.amax(0))
        sq = rows.double().pow(2)
        self.sumsq = sq.sum(0) if self.sumsq is None else self.sumsq + sq.sum(0)
        self.tokens += rows.shape[0]
        self.entries += rows.numel()
        self.peak += float((peak.double() / sq.mean(1).sqrt().clamp(min=1e-12)).sum())
        self.m2 += float(sq.sum())
        self.m4 += float(sq.pow(2).sum())
        self.zero += float((a < peak[:, None] / 14).sum())  # |x| below half a 4-bit step (peak / 7) rounds to 0
        if self.samples is not None and sum(len(s) for s in self.samples) < SAMPLE:
            normed = (rows / peak[:, None].clamp(min=1e-12)).flatten()
            pick = torch.randint(0, normed.numel(), (min(2000, normed.numel()),), device=normed.device)
            self.samples.append(normed[pick].cpu())

    def summary(self):
        absmax = self.absmax.cpu()
        out = {"tokens": self.tokens, "channel_absmax": absmax.tolist(),
               "channel_rms": (self.sumsq / self.tokens).sqrt().cpu().tolist(),
               "channel_max_over_median": float(absmax.max() / absmax.median().clamp(min=1e-12)),
               "peak_to_rms": self.peak / self.tokens,
               "kurtosis": (self.m4 / self.entries) / (self.m2 / self.entries) ** 2,
               "zero_at_4_bits": self.zero / self.entries}
        if self.samples is not None:
            out["samples_over_token_peak"] = torch.cat(self.samples)[:SAMPLE].tolist()
        return out


def kind(name):
    """attn.q / attn.kv / attn.proj / mlp.fc1 / mlp.fc2 for block linears (QuaRot wraps some: `.linear`), else the
    layer's own name."""
    name = name[:-len(".linear")] if name.endswith(".linear") else name
    for k in KINDS:
        if name.endswith("." + k) or name == k:
            return k
    return name


def _rel(err, ref):
    return float(err.double().pow(2).sum().sqrt() / ref.double().pow(2).sum().sqrt().clamp(min=1e-12))


class LinearCapture:
    """Hooks on every linear of `model`: input statistics, weight spread and the simulated W8A8 / W8A4 output error
    of the layer on the inputs it actually receives."""

    def __init__(self, model, sample_layers=()):
        self.layers, self.hooks = {}, []
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            entry = {"stats": TensorStats(keep_samples=any(name.startswith(p) for p in sample_layers)),
                     "err": {"w8a8": 0.0, "w8a4": 0.0}, "calls": 0, "module": module,
                     "fake": {"w8a8": FakeQuantLinear(module, 8, 8), "w8a4": FakeQuantLinear(module, 8, 4)}}
            self.layers[name] = entry
            self.hooks.append(module.register_forward_hook(self._hook(entry)))

    @staticmethod
    def _hook(entry):
        @torch.no_grad()
        def hook(module, inputs, output):
            x = inputs[0]
            entry["stats"].add(x)
            entry["calls"] += 1
            for key, fake in entry["fake"].items():
                entry["err"][key] += _rel(fake.to(x.device)(x).float() - output.float(), output.float())
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()

    def report(self):
        out = {}
        for name, e in self.layers.items():
            if not e["calls"]:
                continue
            w = e["module"].weight.detach().float().abs()
            cols, rows = w.amax(0), w.amax(1)
            out[name] = {"kind": kind(name), "input": e["stats"].summary(),
                         "weight": {"column_absmax": cols.cpu().tolist(),
                                    "column_max_over_median": float(cols.max() / cols.median().clamp(min=1e-12)),
                                    "row_max_over_median": float(rows.max() / rows.median().clamp(min=1e-12))},
                         "output_error": {k: v / e["calls"] for k, v in e["err"].items()}}
        return out


class AttentionCapture:
    """Wraps modules.attention (install BEFORE QuaRot so that it sits under QuaRot's hook and sees the rotated
    tensors): statistics of queries, keys, values and the output, and the output error of a quantized KV cache."""

    def __init__(self):
        from app.robo_jepa.robo_jepa.models.utils import modules
        self.modules, self.stock = modules, modules.attention
        self.stats = {k: TensorStats(keep_samples=True) for k in ("queries", "keys", "values", "output")}
        self.err, self.calls = {"kv8": 0.0, "kv4": 0.0}, 0
        modules.attention = self._attention

    @torch.no_grad()
    def _attention(self, q, k, v, *args, **kwargs):
        out = self.stock(q, k, v, *args, **kwargs)
        for name, t in (("queries", q), ("keys", k), ("values", v), ("output", out)):
            self.stats[name].add(t)
        self.calls += 1
        for name, bits in (("kv8", 8), ("kv4", 4)):
            kq, vq = fake_quant_per_token(k, bits).to(k.dtype), fake_quant_per_token(v, bits).to(v.dtype)
            self.err[name] += _rel(self.stock(q, kq, vq, *args, **kwargs).float() - out.float(), out.float())
        return out

    def remove(self):
        if self.modules.attention == self._attention:
            self.modules.attention = self.stock

    def report(self):
        out = {name: s.summary() for name, s in self.stats.items()}
        out["kv_error"] = {k: v / max(self.calls, 1) for k, v in self.err.items()}
        return out


def prepare(model, method, calib_stats=None, alpha=0.7):
    """Install the attention capture, then apply one method's function-preserving transformation to a predictor
    (in that order, so the capture sits under QuaRot's hook and records the rotated tensors)."""
    from . import quarot
    from .smoothquant import smooth_model
    quarot.remove()
    attention = AttentionCapture()
    if method == "smoothquant":
        smooth_model(model, calib_stats, alpha)
    elif method == "quarot":
        quarot.rotate(model)
    elif method != "released":
        attention.remove()
        raise ValueError(f"unknown method {method!r}")
    return attention


def finish(linear, attention):
    """Remove the captures of one method and return its report."""
    from . import quarot
    linear.remove()
    quarot.remove()  # first: it restores the function it found installed, which is the capture
    attention.remove()
    report = linear.report()
    return {"linear": report, "linear_by_kind": by_kind(report), "attention": attention.report()}


def by_kind(report):
    """Median over the layers of each kind of every scalar in a LinearCapture report."""
    groups = {}
    for layer in report.values():
        groups.setdefault(layer["kind"], []).append(layer)
    table = {}
    for k, layers in groups.items():
        row = {"layers": len(layers)}
        for section in ("input", "weight", "output_error"):
            for key, value in layers[0].get(section, {}).items():
                if isinstance(value, (int, float)):
                    row[f"{section}.{key}"] = statistics.median(layer[section][key] for layer in layers)
        table[k] = row
    return table


def markdown(results):
    cols = [("input.peak_to_rms", "input peak / RMS"), ("input.kurtosis", "input kurtosis"),
            ("input.zero_at_4_bits", "input rounded to 0 at 4 bits"),
            ("input.channel_max_over_median", "channel absmax max / median"),
            ("weight.column_max_over_median", "weight column max / median"),
            ("output_error.w8a8", "output error W8A8"), ("output_error.w8a4", "output error W8A4")]
    lines = ["| layer | method | " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * (len(cols) + 2)]
    kinds = [k for k in list(KINDS) + ["predictor_embed", "predictor_proj"]
             if any(k in r["linear_by_kind"] for r in results.values())]
    for k in kinds:
        for method, r in results.items():
            row = r["linear_by_kind"].get(k)
            if not row:
                continue
            cells = [f"{100 * row[c]:.2f}%" if "error" in c or "zero" in c else f"{row[c]:.1f}" for c, _ in cols]
            lines.append(f"| {k} ({row['layers']}) | {method} | " + " | ".join(cells) + " |")
    lines += ["", "| attention tensor | method | peak / RMS | kurtosis | rounded to 0 at 4 bits |", "|---|---|---|---|---|"]
    for name in ("queries", "keys", "values", "output"):
        for method, r in results.items():
            s = r["attention"][name]
            lines.append(f"| {name} | {method} | {s['peak_to_rms']:.1f} | {s['kurtosis']:.1f} | "
                         f"{100 * s['zero_at_4_bits']:.1f}% |")
    lines += ["", "| attention output error with a quantized KV cache | 8 bits | 4 bits |", "|---|---|---|"]
    for method, r in results.items():
        e = r["attention"]["kv_error"]
        lines.append(f"| {method} | {100 * e['kv8']:.3f}% | {100 * e['kv4']:.2f}% |")
    return "\n".join(lines)


def main(argv=None):
    from .runner import ROOT, STEPS, positive
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", choices=STEPS, default="1b")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--holdout-data", type=Path, default=Path("data/droid"))
    p.add_argument("--n-clips", type=positive, default=32, help="clips run (the first of the cached holdout set)")
    p.add_argument("--clip-pool", type=positive, default=1024, help="the cached encoded clip set to draw from")
    p.add_argument("--clip-seed", type=int, default=2026)
    p.add_argument("--batch-size", type=positive, default=16)
    p.add_argument("--smooth-alpha", type=float, default=0.7)
    p.add_argument("--calib-stats", type=Path, default=None)
    p.add_argument("--methods", nargs="+", default=["released", "smoothquant", "quarot"],
                   choices=["released", "smoothquant", "quarot"])
    p.add_argument("--out", type=Path, required=True, help="write <out> (JSON, with per-channel arrays) and <out>.md")
    a = p.parse_args(argv)
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from . import bench, fast_planner, kernels
    fast_planner.apply()
    torch.set_grad_enabled(False)
    model_dir = (a.models_dir / f"wm-scaling-{a.model_size}-norms").expanduser().resolve()
    weights = f"cooldown_{a.model_size}_{STEPS[a.model_size]}.pth.tar"
    calib = (a.calib_stats or ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt").resolve()
    clips = bench.holdout_clips(a.holdout_data, lambda: bench.load(model_dir, weights, "none", False, None, None,
                                                                   True)[0], a.clip_pool, a.clip_seed)
    clips = [clips[i] for i in range(min(a.n_clips, len(clips)))]
    results = {}
    for method in a.methods:
        print(f"== {method}", flush=True)
        wm, _ = bench.load(model_dir, weights, "none", False, None, None)
        wm.to("cpu")
        tm = wm.transition_model
        attention = prepare(tm, method, torch.load(calib) if method == "smoothquant" else None, a.smooth_alpha)
        wm.to("cuda")
        depth = len(tm.predictor_blocks)
        linear = LinearCapture(tm, sample_layers=[f"predictor_blocks.{i}." for i in (0, depth // 2, depth - 1)])
        try:
            l1 = bench.holdout_error(wm, clips, a.batch_size, a.clip_seed)
        finally:
            results[method] = finish(linear, attention)
        results[method]["holdout_l1"] = l1["l1"]
        print(json.dumps({"holdout_l1": l1["l1"], "by_kind": results[method]["linear_by_kind"],
                          "kv_error": results[method]["attention"]["kv_error"]}, indent=1), flush=True)
        del wm, tm, linear, attention
        gc.collect()
        torch.cuda.empty_cache()
    settings = (f"{a.model_size} · {len(clips)} DROID holdout clips (seed {a.clip_seed}), KV-cached 9-step rollouts · "
                f"unquantized predictor · medians over the layers of each kind · SmoothQuant alpha {a.smooth_alpha} · "
                f"{torch.cuda.get_device_name()}")
    l1 = " · ".join(f"{m} {r['holdout_l1']:.5f}" for m, r in results.items())
    md = f"{settings}\n\nholdout L1 of the transformed, unquantized predictor: {l1}\n\n{markdown(results)}\n"
    print("\n" + md)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"settings": settings, "machine": kernels.describe(),
                                 "args": {k: str(v) for k, v in vars(a).items()}, "results": results}))
    a.out.with_suffix(".md").write_text(md)
    print(f"wrote {a.out} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
