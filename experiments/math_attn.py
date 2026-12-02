"""Force PyTorch's MATH backend for attention, as a non-flash baseline.

The `fp16 / --attn sdpa` reference is NOT an unoptimised kernel: on both an H200
(sm_90) and an RTX PRO 6000 (sm_120) PyTorch's SDPA dispatches
`pytorch_flash::flash_fwd_kernel`, i.e. FlashAttention-2. This mode pins the
dispatcher to the MATH backend instead, which materialises the attention matrix,
so a grid can show what FlashAttention itself contributes.

Measured cost of doing so, one call at the 1B predictor's shape (S=504, 12 query
heads over 4 KV, head dim 128, causal): 19.4x at B=1, 23.0x at B=4, 60.3x at B=16
and 37.7x at B=64, with 5 to 10x the peak memory. Across 40 blocks that is roughly
2.1x on a whole predictor step at B=16, because attention is only about 2% of a
flash step.

IMPORTANT for anyone reading a table built on this: SmoothQuant acts on the LINEAR
layers and does not touch the attention kernel, so a quantization delta measured
against this baseline credits quantization with FlashAttention's gain. Compare each
variant against the baseline that shares its attention setting.

Patches the same single function `sage_attn` patches, and counts its calls the same
way, so the two are mutually exclusive and equally auditable.
"""

from torch.nn.attention import SDPBackend, sdpa_kernel

from app.robo_jepa.robo_jepa.models.utils import modules as _modules

STATS = {"math": 0, "fallback": 0}
KERNELS = []          # kernel names seen, for the verification the plan asks for
_orig = _modules.attention


def _attention(q, k, v, attn_mask, is_causal=False, proj_drop_prob=0.0, scale=None, use_alibi=False, **kw):
    # Pin the dispatcher for this call only; everything else stays as the stock path.
    STATS["math"] += 1
    with sdpa_kernel(SDPBackend.MATH):
        return _orig(q, k, v, attn_mask, is_causal=is_causal, proj_drop_prob=proj_drop_prob, scale=scale,
                     use_alibi=use_alibi, **kw)


def apply():
    _modules.attention = _attention
    STATS.update(math=0, fallback=0)
    KERNELS.clear()


def remove():
    _modules.attention = _orig


def verify(batch=16, seq=504, heads=12, kv_heads=4, dim=128, causal=True):
    """Read back which CUDA kernel the math backend actually launches.

    The plan asks for the kernel name to be recorded the way it was for FA2, so this
    reports it rather than asserting the backend took effect.
    """
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile

    q = torch.randn(batch, heads, seq, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.float16)
    v = torch.randn(batch, kv_heads, seq, dim, device="cuda", dtype=torch.float16)
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            torch.cuda.synchronize()
    names = [e.key for e in sorted(prof.key_averages(), key=lambda x: -x.self_device_time_total)
             if e.self_device_time_total > 0][:5]
    KERNELS.extend(names)
    flashy = [n for n in names if "flash" in n.lower() or "fmha" in n.lower()]
    return {"kernels": names, "flash_kernels_present": flashy}


if __name__ == "__main__":
    import json
    print(json.dumps(verify(), indent=2))
