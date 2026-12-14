"""8-bit attention for the predictor: the `--attn sage` option.

SageAttention (Zhang et al., ICLR 2025; `pip install --no-deps sageattention==1.0.6`, Triton): int8 Q K^T with
per-block scales after subtracting K's per-channel mean (exact, softmax is shift-invariant per query row), fp16 P V
with fp32 accumulation. `apply()` replaces `modules.attention` (imported by name in modules.py) with a wrapper that
calls `sageattn` for plain unmasked, non-causal, no-dropout attention -- the KV-cached planner path.

Nothing is substituted silently (experiments/kernels.py). `apply()` first runs the kernel once on the device and
raises `KernelUnavailable` if it does not compile or run (it does not on ROCm: Triton's AMD backend rejects it). A
model whose head dimension the kernel does not exist for raises on its first call. Call shapes the kernel cannot
take (a mask, causal, ALiBi, dropout) go to the stock dispatcher, are counted in `STATS` with the reason, and are
reported by `used()` (bench rows, <trial>/kernels.json); `EXPERIMENT_ATTN_STRICT=1` makes them raise instead.

DROID holdout rollout L1 vs fp16 (1024 clips): 100M +0.005%, 1B +0.009%; with w8a8_smooth 100M +0.17%, 1B +0.53%
(w8a8_smooth alone: +0.16%, +0.52%). Predictor step (batch 16, 4 context frames, RTX 5090), fp16 -> fp16 + sage:
100M 57.3 -> 55.6 ms, 1B 255.3 -> 238.2 ms; w8a8_smooth -> w8a8_smooth + sage: 100M 52.6 -> 51.3, 1B 214.8 -> 196.7.
"""

import os

from app.robo_jepa.robo_jepa.models.utils import modules as _modules

from . import kernels

HEAD_DIMS = (64, 96, 128)
STATS = {"sage": 0, "fallback": 0, "fallback_reasons": {}}
_orig = _modules.attention


def _attention(q, k, v, attn_mask, is_causal=False, proj_drop_prob=0.0, scale=None, use_alibi=False, **kw):
    if q.shape[-1] not in HEAD_DIMS:
        raise kernels.KernelUnavailable(f"SageAttention has no kernel for head dimension {q.shape[-1]} (only "
                                        f"{HEAD_DIMS}); refusing to run this model on the stock kernel under "
                                        f"--attn sage")
    reason = ("mask" if attn_mask is not None else "causal" if is_causal else "alibi" if use_alibi
              else "dropout" if proj_drop_prob != 0.0 else None)
    if reason is None:
        from sageattention import sageattn
        STATS["sage"] += 1
        return sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale)  # GQA handled by the kernel
    if os.environ.get("EXPERIMENT_ATTN_STRICT") == "1":
        raise kernels.KernelUnavailable(f"SageAttention cannot take this call ({reason}) and "
                                        f"EXPERIMENT_ATTN_STRICT=1 forbids the stock kernel")
    STATS["fallback"] += 1
    STATS["fallback_reasons"][reason] = STATS["fallback_reasons"].get(reason, 0) + 1
    return _orig(q, k, v, attn_mask, is_causal=is_causal, proj_drop_prob=proj_drop_prob, scale=scale,
                 use_alibi=use_alibi, **kw)


def used():
    """The attention kernel(s) that actually ran since `apply()`."""
    if not STATS["fallback"]:
        return "sage"
    reasons = ", ".join(f"{k} {v}" for k, v in sorted(STATS["fallback_reasons"].items()))
    return (f"sage + stock ({STATS['fallback']} of {STATS['sage'] + STATS['fallback']} calls stock: {reasons})")


def apply(device=None):
    reason = kernels.attn_error("sage", device)  # compiles and runs the kernel once: fail at startup, not mid-run
    if reason:
        raise kernels.KernelUnavailable(f"--attn sage is unavailable on this machine: {reason}. No other kernel is "
                                        f"substituted.")
    _modules.attention = _attention
    STATS.update(sage=0, fallback=0, fallback_reasons={})
    kernels.note(attn="sage")


def remove():
    _modules.attention = _orig
