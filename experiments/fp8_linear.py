# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""FP8 (e4m3) predictor linears: quantization with no calibration data at all.

Why: `--quant w8a8_smooth` needs per-channel activation statistics from DROID clips, which ship only for 100m and
1b. FP8 needs nothing -- its exponent absorbs the persistent channel outliers that SmoothQuant exists to cancel, so
the scale can be a single number computed on the fly.

Measured on an RTX PRO 6000 (sm_120, torch 2.7.1+cu128):
  * `torch._scaled_mm` ROWWISE SCALING IS NOT SUPPORTED on this device; only tensorwise. Asking for it raises
    "Rowwise scaling is not currently supported on your device" (with an fp16 out_dtype the error is reported as
    "Only bf16 high precision output types are supported", which is misleading).
  * Tensorwise e4m3 reaches ~700 TFLOP/s against ~350 for fp16 on the predictor's linear shapes at planner scale
    (18432 rows = batch 16 x tokens), i.e. ~2x. At 256 rows it is 0.99-1.5x: the GEMMs are too small to matter.
  * In a microbenchmark its relative error is FLAT at ~0.0375 whatever the outlier scale, where unsmoothed int8
    per-token rises from 0.012 to 0.060. The flatness is the dynamic range; the floor is e4m3's 3 mantissa bits.

Weights are quantized once at load; activations are quantized per call with a dynamic tensorwise scale.

    python -m experiments.fp8_linear --model-size 100m --models-dir models
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0
STEPS = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 450, "8b": 300}


_COMPILED = {}


def _fp8_mm_eager(xf, wq, w_scale, fast_accum):
    s = (xf.detach().abs().amax() / E4M3_MAX).clamp(min=1e-12).float()
    xq = (xf / s.to(xf.dtype)).to(E4M3)
    return torch._scaled_mm(xq, wq.t(), scale_a=s, scale_b=w_scale,
                            out_dtype=torch.float16, use_fast_accum=fast_accum)


def fused_mm(xf, wq, w_scale, fast_accum):
    """The amax reduction, the scaled copy and the cast are three extra passes over the activations in eager
    mode, which at planner scale costs more than the FP8 GEMM saves. inductor can fuse them into one kernel --
    the same thing experiments/quant.py does for int8 with a hand-written Triton kernel (`w8a8_fused`)."""
    fn = _COMPILED.get("mm")
    if fn is None:
        fn = _COMPILED["mm"] = torch.compile(_fp8_mm_eager, dynamic=False)
    return fn(xf, wq, w_scale, fast_accum)


class FP8Linear(nn.Module):
    """nn.Linear with an e4m3 weight and a dynamic tensorwise e4m3 activation scale."""

    def __init__(self, lin: nn.Linear, fast_accum: bool = False, out_dtype=torch.float16,
                 static: bool = False, fused: bool = False):
        super().__init__()
        self.static = static
        self.fused = fused
        self._static_amax = None
        w = lin.weight.detach().float()
        s = (w.abs().amax() / E4M3_MAX).clamp(min=1e-12)
        self.register_buffer("wq", (w / s).to(E4M3))            # [out, in], contiguous
        self.register_buffer("w_scale", s.reshape(()))
        self.register_buffer("bias", None if lin.bias is None else lin.bias.detach().clone())
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.fast_accum, self.out_dtype = fast_accum, out_dtype

    def forward(self, x):
        shp = x.shape
        xf = x.reshape(-1, shp[-1])
        m = xf.shape[0]
        pad = (-m) % 16                      # _scaled_mm wants the row count aligned
        if pad:
            xf = torch.nn.functional.pad(xf, (0, 0, 0, pad))
        if self.fused:
            out = fused_mm(xf, self.wq, self.w_scale, self.fast_accum)
            if pad:
                out = out[:m]
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out.reshape(*shp[:-1], self.out_features)
        if self.static and self._static_amax is not None:
            af = self._static_amax                      # no per-call reduction over the activations
        else:
            af = float(xf.detach().abs().amax())
            if self.static:
                self._static_amax = af
        if af < 1e-3:                        # degenerate scale: fp16 reciprocal would overflow
            return torch.nn.functional.linear(
                x, (self.wq.to(x.dtype) * self.w_scale.to(x.dtype)),
                None if self.bias is None else self.bias.to(x.dtype))
        inv = E4M3_MAX / af                  # stay in the input dtype: no fp32 materialisation
        xq = xf * inv
        if self.static:
            # a frozen scale must saturate, not overflow: a later activation larger than the calibration
            # amax would otherwise leave the e4m3 range and poison the rollout with inf/nan
            xq = xq.clamp(-E4M3_MAX, E4M3_MAX)
        xq = xq.to(E4M3)
        s = torch.full((), af / E4M3_MAX, dtype=torch.float32, device=xf.device)
        out = torch._scaled_mm(xq, self.wq.t(), scale_a=s, scale_b=self.w_scale,
                               out_dtype=self.out_dtype, use_fast_accum=self.fast_accum)
        if pad:
            out = out[:m]
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*shp[:-1], self.out_features)


def apply_fp8(model: nn.Module, fast_accum=False, skip=(), static=False, fused=False):
    """Replace every nn.Linear under `model` with FP8Linear. Returns the number replaced."""
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, FP8Linear):
            continue
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                full = f"{name}.{cname}" if name else cname
                if any(k in full for k in skip):
                    continue
                dev = child.weight.device
                setattr(mod, cname, FP8Linear(child, fast_accum, static=static, fused=fused).to(dev))
                n += 1
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", required=True, choices=sorted(STEPS))
    p.add_argument("--models-dir", default="models")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--ctx-frames", type=int, default=4)
    p.add_argument("--iters", type=int, default=9)
    p.add_argument("--fast-accum", action="store_true")
    p.add_argument("--fused", action="store_true",
                   help="let inductor fuse amax+scale+cast+GEMM into one kernel")
    p.add_argument("--static-scale", action="store_true",
                   help="freeze the activation scale after the first call: no per-call amax reduction")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT))
    from experiments.bench import load, planner_state, rollout, speed

    size = a.model_size
    mdir = Path(a.models_dir) / f"wm-{size}"
    weights = f"cooldown_{size}_{STEPS[size]}k.pth.tar"
    print(f"loading {mdir}/{weights}", flush=True)
    wm, _ = load(mdir, weights, "none", False, 0.7, None, encoder=False)

    acts = torch.randn(a.samples, a.horizon, 7, generator=torch.Generator().manual_seed(1)) * 0.05
    acts[..., 3:] = 0

    st = planner_state(wm, a.samples, a.ctx_frames)
    ref = rollout(wm, st, acts).features.detach().float().cpu()
    sp_ref = speed(wm, a.samples, a.horizon, a.ctx_frames, a.iters)
    print(f"fp16   {sp_ref['step_ms']:7.2f} ms/step   peak {sp_ref['peak_mem_mb']:8.1f} MB", flush=True)

    n = apply_fp8(wm.transition_model, fast_accum=a.fast_accum, static=a.static_scale, fused=a.fused)
    print(f"replaced {n} linears with FP8Linear (tensorwise e4m3)", flush=True)

    st8 = planner_state(wm, a.samples, a.ctx_frames)
    out8 = rollout(wm, st8, acts).features.detach().float().cpu()
    sp8 = speed(wm, a.samples, a.horizon, a.ctx_frames, a.iters)
    rel = float((out8 - ref).norm() / ref.norm().clamp(min=1e-12))
    print(f"fp8    {sp8['step_ms']:7.2f} ms/step   peak {sp8['peak_mem_mb']:8.1f} MB", flush=True)
    print(f"speedup {sp_ref['step_ms'] / sp8['step_ms']:.3f}x   "
          f"final-frame relative error vs fp16 {rel:.5f}")
    res = {"size": size, "n_linears": n, "fp16": sp_ref, "fp8": sp8,
           "speedup": sp_ref["step_ms"] / sp8["step_ms"], "rel_err_vs_fp16": rel,
           "fast_accum": a.fast_accum, "static_scale": a.static_scale, "fused": a.fused}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
