# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""The RoPE fast paths of RoPEAttention (RJ_ROPE=tables|fused|keys) give the reference path's tensors bit for bit.

Runs on the CPU in fp32; set RJ_ROPE_TEST_DEVICE=cuda to run the same tests on a GPU under fp16 autocast (the
planner's arithmetic). Every comparison is torch.equal. The rotated-key cache (`keys`) rests on one property the
other modes do not need: the sine and cosine of a position are the same wherever the position sits in a tensor (a
cached frame moves up the attention window as the rollout advances)."""

import contextlib
import os
import unittest

import torch

from app.robo_jepa.robo_jepa.models.utils import modules
from app.robo_jepa.robo_jepa.models.utils.modules import KeyValueCache, RoPEAttention, rotate_queries_or_keys

DEVICE = os.environ.get("RJ_ROPE_TEST_DEVICE", "cpu")
GH, GW, DIM, HEADS, KV_HEADS = 3, 4, 64, 4, 2
FAST = ("tables", "fused", "keys")


def autocast():
    return torch.amp.autocast("cuda", dtype=torch.float16) if DEVICE == "cuda" else contextlib.nullcontext()


def make(views=2, view_embed=True, interleave=False, kv_heads=KV_HEADS):
    torch.manual_seed(0)
    attn = RoPEAttention(DIM, num_heads=HEADS, num_kv_heads=kv_heads, attn_impl="sdpa", grid_height=GH, grid_width=GW,
                         grid_views=views, layer_id=0, rope_interleave=interleave, use_qk_norm=True,
                         qk_norm_type="rmsnorm", num_view_embeddings=3 if view_embed else None)
    if attn.view_embed is not None:
        torch.nn.init.normal_(attn.view_embed.weight)  # zero at construction: the bias would not be exercised
    return attn.eval().to(DEVICE)


def new_cache(attn, batch, tokens_per_step, cache_len, evicted=None):
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    return KeyValueCache(layers=1, batch=batch, frame_tokens=tokens_per_step, cache_len=cache_len,
                         num_heads=attn.num_kv_heads, head_dim=attn.head_dim, dtype=dtype, device=DEVICE,
                         evicted=evicted)


def rollout(attn, mode, steps=11, cache_len=4, batch=2, extra=2, views=2, first_frames=1, peek_at=(), history_at=None,
            evicted=None):
    """Outputs of `steps` cached single-frame calls (the planner's path). `first_frames` > 1 starts with a
    multi-frame call, `peek_at` steps run with update_cache=False first, `history_at` swaps the cache for
    select_history() of itself at that step."""
    modules.set_rope_mode(mode)
    tps = GH * GW * views + extra
    cache = new_cache(attn, batch, tps, cache_len, evicted)
    view_ids = torch.tensor([[0, 2], [1, 0]][:batch], device=DEVICE)[:, :views] if attn.view_embed is not None else None
    g = torch.Generator().manual_seed(1)
    outs, filled = [], 0
    kw = dict(extra_tokens=extra, runtime_views=views, runtime_grid_h=GH, runtime_grid_w=GW, view_ids=view_ids)
    with torch.no_grad(), autocast():
        for t in range(steps):
            frames = first_frames if t == 0 else 1
            x = torch.randn(batch, frames * tps, DIM, generator=g).to(DEVICE)
            mask = None
            if frames > 1:  # block-causal mask over the frames of a multi-frame call
                frame = torch.arange(frames * tps, device=DEVICE) // tps
                mask = frame[:, None] >= frame[None, :]
            if t in peek_at:
                outs.append(attn(x, attn_mask=mask, cache=cache, cache_size=filled, update_cache=False, **kw))
            if t == history_at:
                cache = cache.select_history(filled - 1, cache_len)
                filled -= 1
            outs.append(attn(x, attn_mask=mask, cache=cache, cache_size=filled, **kw))
            filled = min(cache_len, filled + frames)
    modules.set_rope_mode("off")
    return [o.float().cpu() for o in outs], cache


class RopeCacheTest(unittest.TestCase):
    def tearDown(self):
        modules.set_rope_mode("off")

    def assert_same(self, new, ref, mode, what):
        self.assertEqual(len(new), len(ref))
        for i, (a, b) in enumerate(zip(new, ref)):
            self.assertTrue(torch.equal(a, b), f"{what}: {mode}, call {i}: max difference "
                                               f"{float((a - b).abs().max()):.3g}")

    def test_tables_and_rotation_are_the_reference_arithmetic(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(2, 3, 10, 8, generator=g).to(DEVICE)
        pos = torch.arange(10, device=DEVICE) // 3 + 5
        for interleave in (False, True):
            sin, cos = modules.rope_tables(pos, 8, x.dtype, x.device, interleave)
            self.assertTrue(torch.equal(modules.rope_apply(x, sin, cos), rotate_queries_or_keys(x, pos, interleave)))

    def test_cached_rollout_is_identical_past_eviction(self):
        """11 single-frame steps through a 4-frame cache: seven evictions."""
        cases = {"two views, extra tokens, view bias": dict(),
                 "no extra tokens": dict(extra=0),
                 "no view bias": dict(view_embed=False),
                 "one view": dict(views=1, view_embed=False),
                 "interleaved tables": dict(interleave=True),
                 "equal head counts": dict(kv_heads=HEADS),
                 "one candidate": dict(batch=1)}
        for what, case in cases.items():
            make_kw = {k: case[k] for k in ("views", "view_embed", "interleave", "kv_heads") if k in case}
            run_kw = {k: case[k] for k in ("extra", "views", "batch") if k in case}
            attn = make(**make_kw)
            ref, cache = rollout(attn, "off", **run_kw)
            self.assertEqual(cache.evicted[0], 7)
            for mode in FAST:
                self.assert_same(rollout(attn, mode, **run_kw)[0], ref, mode, what)

    def test_other_cache_calls_are_identical(self):
        attn = make()
        cases = {"multi-frame first call": dict(first_frames=3),
                 "first call fills the cache": dict(first_frames=4),
                 "first call overflows the cache": dict(first_frames=5, steps=4),
                 "calls that do not update the cache": dict(peek_at=(0, 2, 6)),
                 "a cache cut by select_history": dict(history_at=6),
                 "a cache that starts past frame 0": dict(evicted=[3])}
        for what, case in cases.items():
            ref, _ = rollout(attn, "off", **case)
            for mode in FAST:
                self.assert_same(rollout(attn, mode, **case)[0], ref, mode, what)

    def test_uncached_forward_is_identical(self):
        attn, views, extra, frames = make(), 2, 2, 5
        tps = GH * GW * views + extra
        x = torch.randn(2, frames * tps, DIM, generator=torch.Generator().manual_seed(2)).to(DEVICE)
        frame = torch.arange(frames * tps, device=DEVICE) // tps
        mask = frame[:, None] >= frame[None, :]
        kw = dict(attn_mask=mask, extra_tokens=extra, runtime_views=views, runtime_grid_h=GH, runtime_grid_w=GW,
                  view_ids=torch.tensor([0, 2], device=DEVICE))
        with torch.no_grad(), autocast():
            ref = attn(x, **kw)
            for mode in FAST:
                modules.set_rope_mode(mode)
                self.assertTrue(torch.equal(attn(x, **kw), ref), mode)

    def test_tables_are_built_once_per_layout(self):
        attn = make()
        rollout(attn, "fused")
        modules.set_rope_mode("fused")  # set_rope_mode clears the plans
        tps = GH * GW * 2 + 2
        x = torch.randn(2, tps, DIM).to(DEVICE)
        kw = dict(extra_tokens=2, runtime_views=2, runtime_grid_h=GH, runtime_grid_w=GW)
        with torch.no_grad(), autocast():
            for _ in range(3):  # three rollouts over the same layouts, as CEM iterations are
                cache = new_cache(attn, 2, tps, 4)
                for t in range(6):
                    attn(x, cache=cache, cache_size=min(t, 4), **kw)
                if _ == 0:
                    built = modules.ROPE_STATS["builds"]
        self.assertEqual(built, 6)  # one layout per step: window length and first frame
        self.assertEqual(modules.ROPE_STATS["builds"], built)

    def test_plans_are_bounded(self):
        attn = make()
        rollout(attn, "fused", steps=modules.ROPE_PLANS_MAX + 20, cache_len=2)
        self.assertLessEqual(len(modules._ROPE_PLANS), modules.ROPE_PLANS_MAX)

    def test_tensor_time_offset_uses_the_reference_path(self):
        """A 0-dim tensor as the cache's first frame (the compiled step programs) cannot key a table."""
        attn = make()
        ref, _ = rollout(attn, "off", evicted=torch.tensor(3, device=DEVICE))
        for mode in FAST:
            new, _ = rollout(attn, mode, evicted=torch.tensor(3, device=DEVICE))
            self.assertEqual(modules.ROPE_STATS["builds"], 0)
            for a, b in zip(new, ref):
                self.assertTrue(torch.equal(a, b), mode)

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            modules.set_rope_mode("fast")


if __name__ == "__main__":
    unittest.main()
