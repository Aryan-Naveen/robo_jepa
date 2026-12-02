"""An unfused attention baseline, for showing what fusion itself contributes.

WHY THIS IS NOT A `sdpa_kernel(MATH)` CONTEXT MANAGER. The model's own attention
helper pins its backend list from the inside:

    with torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                                         SDPBackend.EFFICIENT_ATTENTION]):
        x = F.scaled_dot_product_attention(...)

An outer context is overridden by that inner one, so wrapping the call does
nothing at all -- the first version of this file did exactly that, counted 1120
patched calls, and produced a step time identical to the flash baseline
(105.3 against 105.2 ms). The only way to get an unfused path without editing
the shared helper is to compute attention here.

WHAT THIS MEASURES, stated precisely because the label matters. It is the
textbook three-step attention -- q @ kᵀ, softmax, @ v -- in the inputs' own
dtype, so the matrix products still use tensor cores. It therefore isolates
FUSION alone. That is a different quantity from PyTorch's MATH backend, which at
this shape also drops to `cutlass_80_simt_sgemm`, an fp32 SIMT kernel with no
tensor cores at all, and so conflates fusion with precision and hardware path.
Fusion alone is the more meaningful comparison, and it is the one reported.

Reading a quantization delta against this baseline still needs care: SmoothQuant
acts on the LINEAR layers and does not touch attention, so comparing it to an
unfused-attention baseline credits quantization with attention's fusion gain.
Compare each variant against the baseline that shares its attention setting.
"""

import math

import torch

from app.robo_jepa.robo_jepa.models.utils import modules as _modules

STATS = {"math": 0, "fallback": 0}
_orig = _modules.attention


def _unfused(q, k, v, attn_mask, is_causal=False, proj_drop_prob=0.0, scale=None, use_alibi=False, **kw):
    # Anything this path does not model exactly is handed back to the real helper,
    # so a variant can never be silently measured on a different computation.
    if use_alibi or proj_drop_prob:
        STATS["fallback"] += 1
        return _orig(q, k, v, attn_mask, is_causal=is_causal, proj_drop_prob=proj_drop_prob,
                     scale=scale, use_alibi=use_alibi, **kw)

    STATS["math"] += 1
    groups = q.shape[1] // k.shape[1]
    if groups > 1:                       # group-query attention, expanded explicitly
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * s
    if attn_mask is not None:
        scores = scores + attn_mask if attn_mask.dtype != torch.bool else scores.masked_fill(~attn_mask, float("-inf"))
    if is_causal:
        M, N = scores.shape[-2], scores.shape[-1]
        causal = torch.ones(M, N, device=scores.device, dtype=torch.bool).tril(diagonal=N - M)
        scores = scores.masked_fill(~causal, float("-inf"))
    return (scores.softmax(dim=-1).to(v.dtype) @ v)


def apply():
    _modules.attention = _unfused
    STATS.update(math=0, fallback=0)


def remove():
    # Only undo our own patch. Restoring unconditionally would clobber whatever
    # else is installed -- which is exactly the bug this guards against.
    if _modules.attention is _unfused:
        _modules.attention = _orig


def selftest(batch=4, seq=128, heads=12, kv_heads=4, dim=128):
    """Check the unfused path against the model's own helper before trusting a row."""
    q = torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.float16)
    v = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.float16)
    ref = _orig(q, k, v, None, is_causal=True)
    got = _unfused(q, k, v, None, is_causal=True)
    diff = (ref.float() - got.float()).abs()
    return {"max_abs_diff": diff.max().item(), "mean_abs": ref.float().abs().mean().item(),
            "shapes_match": tuple(ref.shape) == tuple(got.shape)}


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, "/orcd/pool/006/yutong12/robojepa/run2/robo_jepa")
    print(json.dumps(selftest(), indent=2))
