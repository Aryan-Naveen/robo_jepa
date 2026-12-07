# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Where the time of one predictor call goes (`python -m experiments.profile_ops`, handoff.md 4.3).

The planner-shaped rollout of `experiments bench` (a batch-1 context repeated to `--batch-size` candidates, rolled
out `--horizon` KV-cached steps under fp16 autocast) is run with a timer around every operation:

  attention kernel (QK^T, softmax, PV)        modules.attention: the call SageAttention / FlashAttention replace
  attention projections (q, kv, proj)         the linear layers inside attention
  MLP linears                                 fc1, fc2 (fc3 with SwiGLU)
  embedding and output linears                predictor_embed, predictor_proj, action / state encoders
  norms                                       block norms, the output norm, the per-head q / k norms
  RoPE                                        rotate_queries_or_keys on queries and on all cached keys
  KV-cache read/write                         KeyValueCache.update
  MLP activation                              GELU / SiLU
  attention glue (positions, reshape, concat) the rest of the attention module's forward
  other                                       residual adds, token assembly, WorldModel.step bookkeeping

SmoothQuant and QuaRot act on the linear rows, SageAttention and FlashAttention-3 on the kernel row.

Every region synchronises the GPU when it starts and when it ends, and a region's time excludes the regions inside
it, so the rows add up to the instrumented step. Synchronising that often slows the step down (without it the CPU
queues operations while the GPU works; with it the two no longer overlap); the same rollout is therefore also timed
without any instrumentation and the gap is reported as "instrumentation overhead".

A second view has no timers at all: the uninstrumented step is timed again with one operation replaced by a no-op
of the right output shape (the attention kernel returns its queries, a linear layer returns zeros, a norm, RoPE or
activation returns its input). "saved" is what the step would gain if that operation were free: the upper bound on
what a faster kernel for it can buy. The outputs are wrong in those runs; only their time is used.

    python -m experiments.profile_ops --model-size 1b --batch-size 1 4 16 64 --variants fp16 w8a8_fused \\
        --out outputs/e3/profile/1b_ctx2_h2.json
"""

import argparse
import gc
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

KERNEL = "attention kernel (QK^T, softmax, PV)"
ATTN_LINEAR = "attention projections (q, kv, proj)"
MLP_LINEAR = "MLP linears"
OTHER_LINEAR = "embedding and output linears"
NORM = "norms"
ROPE = "RoPE"
CACHE = "KV-cache read/write"
ACT = "MLP activation"
GLUE = "attention glue (positions, reshape, concat)"
OTHER = "other (residual adds, token assembly, step bookkeeping)"
ORDER = (KERNEL, ATTN_LINEAR, MLP_LINEAR, OTHER_LINEAR, NORM, ROPE, CACHE, ACT, GLUE, OTHER)
LINEAR_ROWS = (ATTN_LINEAR, MLP_LINEAR, OTHER_LINEAR)
KNOCKOUTS = (KERNEL, ATTN_LINEAR, MLP_LINEAR, NORM, ROPE, ACT)


class OpTimer:
    """Exclusive wall time per category. Regions nest; a region's seconds exclude the regions inside it."""

    def __init__(self, clock=time.perf_counter, sync=None):
        self.clock = clock
        self.sync = sync if sync is not None else (torch.cuda.synchronize if torch.cuda.is_available() else lambda: None)
        self.seconds, self.calls, self._stack = {}, {}, []

    @contextmanager
    def region(self, name):
        self.sync()
        frame = [self.clock(), 0.0]  # start, seconds spent in child regions
        self._stack.append(frame)
        try:
            yield
        finally:
            self.sync()
            elapsed = self.clock() - frame[0]
            self._stack.pop()
            if self._stack:
                self._stack[-1][1] += elapsed
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed - frame[1]
            self.calls[name] = self.calls.get(name, 0) + 1

    def wrap(self, function, name):
        def timed(*args, **kwargs):
            with self.region(name):
                return function(*args, **kwargs)
        return timed

    def reset(self):
        self.seconds, self.calls = {}, {}


def category(name, module):
    """The row a module's own forward time belongs to, or None for containers (their time is their children's)."""
    from app.robo_jepa.robo_jepa.models.utils.modules import Attention, RoPEAttention
    leaf = name.rsplit(".", 1)[-1]
    if isinstance(module, (RoPEAttention, Attention)):
        return GLUE
    if isinstance(module, nn.Identity):
        return None
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)) or "norm" in leaf:
        return NORM if not list(module.children()) else None
    if hasattr(module, "in_features") and hasattr(module, "out_features"):  # nn.Linear and its int8 replacements
        if ".attn." in f".{name}" and leaf in ("q", "kv", "qkv", "proj"):
            return ATTN_LINEAR
        if ".mlp." in f".{name}" and leaf in ("fc1", "fc2", "fc3"):
            return MLP_LINEAR
        return OTHER_LINEAR
    if leaf == "act" and ".mlp." in f".{name}":
        return ACT
    return None


def instrument(model, timer):
    """Time every operation of `model` (a predictor or a block). Returns a function that removes the timers."""
    from app.robo_jepa.robo_jepa.models.utils import modules
    wrapped = []
    for name, module in model.named_modules():
        row = category(name, module)
        if row is not None:
            module.forward = timer.wrap(module.forward, row)  # an instance attribute shadowing the class method
            wrapped.append(module)
    stock = (modules.attention, modules.rotate_queries_or_keys, modules.KeyValueCache.update)
    modules.attention = timer.wrap(stock[0], KERNEL)
    modules.rotate_queries_or_keys = timer.wrap(stock[1], ROPE)
    modules.KeyValueCache.update = timer.wrap(stock[2], CACHE)

    def undo():
        for module in wrapped:
            del module.forward
        modules.attention, modules.rotate_queries_or_keys, modules.KeyValueCache.update = stock

    return undo


def _zeros(out_features):
    def forward(x):
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        return torch.empty(*x.shape[:-1], out_features, device=x.device, dtype=dtype)  # allocated, never filled
    return forward


def knockout(model, row):
    """Replace every operation of one row by a no-op with the right output shape. Returns the undo function."""
    from app.robo_jepa.robo_jepa.models.utils import modules
    if row not in KNOCKOUTS:
        raise ValueError(f"cannot remove {row!r}; choose from {KNOCKOUTS}")
    if row in (KERNEL, ROPE):
        name = "attention" if row == KERNEL else "rotate_queries_or_keys"
        stock = getattr(modules, name)
        setattr(modules, name, (lambda q, *a, **k: q) if row == KERNEL else (lambda x, *a, **k: x))
        return lambda: setattr(modules, name, stock)
    replaced = []
    for name, module in model.named_modules():
        if category(name, module) == row:
            module.forward = _zeros(module.out_features) if row in LINEAR_ROWS else (lambda x: x)
            replaced.append(module)

    def undo():
        for module in replaced:
            del module.forward

    return undo


def savings(plain_step_ms, without):
    return {row: {"step_ms_without": ms, "saved_ms": plain_step_ms - ms, "saved_share": 1 - ms / plain_step_ms}
            for row, ms in without.items()}


def summarise(seconds, calls, steps, plain_step_ms):
    total = sum(seconds.values())
    step_ms = 1e3 * total / steps
    row = {"instrumented_step_ms": step_ms, "plain_step_ms": plain_step_ms,
           "instrumentation_overhead": step_ms / plain_step_ms - 1,
           "ms": {k: 1e3 * v / steps for k, v in seconds.items()},
           "share": {k: v / total for k, v in seconds.items()},
           "calls_per_step": {k: v / steps for k, v in calls.items()}}
    row["share_linear"] = sum(row["share"].get(k, 0.0) for k in LINEAR_ROWS)
    row["share_kernel"] = row["share"].get(KERNEL, 0.0)
    return row


def profile(wm, samples, horizon, ctx_frames, iters, warmup=3):
    """Plain and instrumented timing of the same rollout."""
    from .bench import planner_state, rollout, speed
    plain = speed(wm, samples, horizon, ctx_frames, iters, warmup)
    state = planner_state(wm, samples, ctx_frames)
    actions = torch.randn(samples, horizon, 7, generator=torch.Generator().manual_seed(1)) * 0.05
    actions[..., 3:] = 0
    timer = OpTimer()
    undo = instrument(wm.transition_model, timer)
    try:
        for _ in range(2):
            rollout(wm, state, actions)
        timer.reset()
        for _ in range(iters):
            with timer.region(OTHER):
                rollout(wm, state, actions)
    finally:
        undo()
    row = summarise(timer.seconds, timer.calls, iters * horizon, plain["step_ms"])
    row.update(peak_mem_mb=plain["peak_mem_mb"], kv_cache_mb=plain["kv_cache_mb"])
    without = {}
    for op in KNOCKOUTS:  # the timer-free view: the same rollout with one operation removed
        undo = knockout(wm.transition_model, op)
        try:
            without[op] = speed(wm, samples, horizon, ctx_frames, iters, warmup)["step_ms"]
        finally:
            undo()
    row["knockout"] = savings(plain["step_ms"], without)
    return row


def table(rows):
    """One column per (variant, batch): ms per step and share; the last rows give the totals and the overhead."""
    head = ["operation"] + [f"{r['variant']} · B={r['batch_size']}" for r in rows]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def cell(r, k):
        if "unavailable" in r:
            return "unavailable"
        return f"{r['ms'].get(k, 0.0):.2f} ms ({100 * r['share'].get(k, 0.0):.1f}%)"

    for k in ORDER:
        lines.append("| " + " | ".join([k] + [cell(r, k) for r in rows]) + " |")
    for label, f in (("all linear layers", lambda r: f"{100 * r['share_linear']:.1f}%"),
                     ("instrumented step", lambda r: f"{r['instrumented_step_ms']:.1f} ms"),
                     ("uninstrumented step", lambda r: f"{r['plain_step_ms']:.1f} ms"),
                     ("instrumentation overhead", lambda r: f"{100 * r['instrumentation_overhead']:+.1f}%")):
        lines.append("| " + " | ".join([f"**{label}**"] + ["unavailable" if "unavailable" in r else f(r)
                                                           for r in rows]) + " |")
    lines += ["", "Uninstrumented step with one operation replaced by a no-op (ms saved, share of the step):", "",
              "| operation removed | " + " | ".join(head[1:]) + " |", "|" + "---|" * len(head)]
    for k in KNOCKOUTS:
        cells = ["unavailable" if "unavailable" in r else
                 f"{r['knockout'][k]['saved_ms']:.1f} ms ({100 * r['knockout'][k]['saved_share']:.1f}%)" for r in rows]
        lines.append("| " + " | ".join([k] + cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    from .runner import QUANT_MODES, STEPS, positive
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", choices=STEPS, default="1b")
    p.add_argument("--variants", nargs="+", default=["fp16"], help="<quant>[+sage], as in `experiments bench`")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--batch-size", type=positive, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--ctx-frames", type=positive, default=2)
    p.add_argument("--horizon", type=positive, default=2)
    p.add_argument("--iters", type=positive, default=10, help="timed rollouts per measurement")
    p.add_argument("--smooth-alpha", type=float, default=0.7)
    p.add_argument("--calib-stats", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="write <out> (JSON) and <out>.md")
    a = p.parse_args(argv)
    from . import bench, fast_planner, kernels
    fast_planner.apply()
    torch.set_grad_enabled(False)
    model_dir = (a.models_dir / f"wm-scaling-{a.model_size}-norms").expanduser().resolve()
    weights = f"cooldown_{a.model_size}_{STEPS[a.model_size]}.pth.tar"
    calib = (a.calib_stats or bench.ROOT / "experiments" / "calib" / f"droid_{a.model_size}.pt").resolve()
    rows = []
    for name in a.variants:
        quant, sage = bench.parse_variant(name, QUANT_MODES)
        gone = bench.unavailable_row(name, quant, sage)
        if gone:
            rows += [dict(gone, batch_size=b) for b in a.batch_size]
            print(gone, flush=True)
            continue
        wm, _ = bench.load(model_dir, weights, quant, sage, a.smooth_alpha, calib)
        for b in a.batch_size:
            try:
                row = profile(wm, b, a.horizon, a.ctx_frames, a.iters)
            except torch.OutOfMemoryError as exc:  # an out-of-memory at a batch size is a result to record
                row = {"unavailable": f"out of memory: {str(exc).splitlines()[0][:120]}"}
                gc.collect()
                torch.cuda.empty_cache()
            rows.append({"variant": name, "batch_size": b, **row})
            print(f"== {name} B={b}: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                                     for k, v in row.items() if not isinstance(v, dict)}), flush=True)
        del wm
        gc.collect()
        torch.cuda.empty_cache()
    settings = (f"{a.model_size} · {a.ctx_frames} context frames · horizon {a.horizon} · {a.iters} rollouts per "
                f"measurement · {torch.cuda.get_device_name()} · ms per predictor step (share of the instrumented "
                f"step)")
    md = f"{settings}\n\n{table(rows)}\n"
    print("\n" + md)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"settings": settings, "machine": kernels.describe(),
                                 "args": {k: str(v) for k, v in vars(a).items()}, "rows": rows}, indent=2))
    a.out.with_suffix(".md").write_text(md)
    print(f"wrote {a.out} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
