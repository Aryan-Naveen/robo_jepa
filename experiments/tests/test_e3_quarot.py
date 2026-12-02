# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""QuaRot for the predictor (experiments/quarot.py): the rotations leave the function unchanged; only the
quantization that follows changes it."""
import unittest

import torch

from experiments import quarot


_built = []


def tiny_predictor(seed=0):
    """The 1B predictor's architecture switches at toy size: RMSNorm, per-head q/k RMSNorm, 4 query heads on 2
    key/value heads, RoPE with view conditioning, action and state tokens, multi-embodiment, local causal window."""
    import copy
    from app.robo_jepa.robo_jepa.models.predictor import vit_predictor
    if not _built:  # building takes seconds (attention masks); the tests share one skeleton and re-draw its weights
        _built.append(vit_predictor(
            grid_height=2, grid_width=3, embed_dim=40, predictor_embed_dim=96, depth=2, num_heads=4, num_kv_heads=2,
            norm_type="rmsnorm", num_views=2, view_map=[0, 1, 2], action_conditioning="token", action_tokens=1,
            action_dim=16, state_tokens=1, state_dim=16, use_multiembodiment_proj=True,
            embodiment_list=["a", "b", "c"], local_attn_window=[8, -1, -1], use_rope=True, attn_impl="sdpa",
            encoder_layernorm=True, use_view_tokens=False, use_strong_view_conditioning=True, use_qk_norm=True,
            qk_norm_type="rmsnorm", num_frames=16, uniform_power=True, use_activation_checkpointing=False,
            view_groups_v=[1, 2]))
    model = copy.deepcopy(_built[0])
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():  # the released weights are not at their initial values: neither are these
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if "norm" in name and name.endswith("weight"):
                p.copy_(torch.rand(p.shape, generator=g) + 0.5)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return model.double().eval()


def inputs(batch=2, frames=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(batch, frames, 2, 2, 3, 40, generator=g, dtype=torch.float64)
    actions = torch.randn(batch, frames, 16, generator=g, dtype=torch.float64)
    states = torch.randn(batch, frames, 16, generator=g, dtype=torch.float64)
    return feats, actions, states, torch.tensor([[0, 2]] * batch), torch.tensor([1] * batch)


@torch.no_grad()
def full(model, feats, actions, states, views, emb):
    return model(feats, actions, states=states, view_map=views, embodiment_ids=emb)[0]


@torch.no_grad()
def cached(model, feats, actions, states, views, emb):
    """Frame by frame through the KV cache, as WorldModel.step does."""
    cache, outs = None, []
    for t in range(feats.shape[1]):
        size = 0 if cache is None else cache.pointer[0]
        out, _, _, cache = model(feats[:, t:t + 1], actions[:, t:t + 1], states=states[:, t:t + 1], use_cache=True,
                                 cache=cache, input_position=t, cache_size=size, view_map=views, embodiment_ids=emb)
        outs.append(out)
    return torch.cat(outs, dim=1)


class HadamardTest(unittest.TestCase):
    def test_orders_the_predictors_need(self):
        for n in (1, 2, 4, 8, 12, 20, 24, 96, 128, 384, 1536):
            h = quarot.hadamard(n)
            self.assertEqual(tuple(h.shape), (n, n))
            self.assertTrue(torch.equal(h.abs(), torch.ones(n, n, dtype=h.dtype)))
            self.assertTrue(torch.equal(h @ h.T, n * torch.eye(n, dtype=h.dtype)))
        for n in (3, 6, 28):  # not a multiple of 4, or beyond the constructions implemented
            self.assertIsNone(quarot.hadamard(n))

    def test_fast_transform_is_the_dense_product(self):
        g = torch.Generator().manual_seed(0)
        for n in (8, 24, 96):
            x = torch.randn(3, 5, n, generator=g, dtype=torch.float64)
            dense = x @ (quarot.hadamard(n) / n ** 0.5)
            self.assertTrue(torch.allclose(quarot.hadamard_transform(x), dense, atol=1e-12))
            back = quarot.hadamard_transform(quarot.hadamard_transform(x), inverse=True)
            self.assertTrue(torch.allclose(back, x, atol=1e-12))

    def test_run_time_transforms_ignore_the_callers_autocast(self):
        """Half precision cannot carry a Hadamard sum over thousands of entries."""
        import torch.nn as nn
        lin = nn.Linear(96, 8)
        mix = quarot.MixThenLinear(lin, torch.ones(96))
        x = torch.randn(2, 96) * 300
        ref = mix.mix(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.equal(mix.mix(x), ref))

    def test_random_orthogonal_fallback(self):
        q = quarot.orthogonal(6, torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(q @ q.T, torch.eye(6, dtype=q.dtype), atol=1e-12))


class RotationTest(unittest.TestCase):
    def tearDown(self):
        quarot.remove()

    def test_rotation_preserves_the_uncached_forward(self):
        model, x = tiny_predictor(), inputs()
        ref = full(model, *x)
        info = quarot.rotate(model, seed=0)
        self.assertLess(float((full(model, *x) - ref).abs().max()), 1e-9)
        self.assertEqual(info["rotated_blocks"], 2)

    def test_rotation_preserves_the_kv_cached_rollout(self):
        model, x = tiny_predictor(), inputs()
        ref = cached(model, *x)
        self.assertLess(float((full(model, *x) - ref).abs().max()), 1e-9)  # the fixture's two paths agree
        quarot.rotate(model, seed=0)
        self.assertLess(float((cached(model, *x) - ref).abs().max()), 1e-9)

    def test_norm_gains_are_folded_into_the_linears_that_read_them(self):
        model = tiny_predictor()
        quarot.rotate(model, seed=0)
        for name, p in model.named_parameters():
            if name.endswith(("norm1.weight", "norm2.weight", "predictor_norm.weight")):
                self.assertTrue(torch.equal(p, torch.ones_like(p)), name)

    def test_rotation_spreads_an_outlier_channel_of_the_residual_stream(self):
        model, x = tiny_predictor(), inputs()
        with torch.no_grad():
            model.predictor_embed.weight[7] *= 40  # one residual channel far larger than the rest
            model.predictor_embed.bias[7] *= 40

        def peak_to_rms(m):
            seen = []
            hook = m.predictor_blocks[0].norm1.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0]))
            full(m, *x)
            hook.remove()
            r = seen[0].reshape(-1, seen[0].shape[-1])
            return float((r.abs().amax(1) / r.pow(2).mean(1).sqrt()).mean())

        before = peak_to_rms(model)
        quarot.rotate(model, seed=0)
        self.assertLess(peak_to_rms(model), 0.5 * before)

    def test_layernorm_predictors_are_refused(self):
        from app.robo_jepa.robo_jepa.models.predictor import vit_predictor
        model = vit_predictor(grid_height=2, grid_width=2, embed_dim=16, predictor_embed_dim=32, depth=1, num_heads=2,
                              num_views=1, action_tokens=1, action_dim=7, use_rope=True, attn_impl="sdpa")
        with self.assertRaises(NotImplementedError):
            quarot.rotate(model)


class QuantizedTest(unittest.TestCase):
    def tearDown(self):
        quarot.remove()

    def error(self, variant, seed=0):
        from experiments.quant import apply_variant
        model, x = tiny_predictor(seed), inputs()
        ref = cached(model, *x)
        info = apply_variant(model, variant)
        return float((cached(model, *x) - ref).abs().mean() / ref.abs().mean()), info, model

    def test_variant_names(self):
        self.assertEqual(quarot.parse("quarot_fp"), dict(w_bits=None, a_bits=None, kv_bits=None))
        self.assertEqual(quarot.parse("quarot_w8a4"), dict(w_bits=8, a_bits=4, kv_bits=None))
        self.assertEqual(quarot.parse("quarot_w8a4_kv4"), dict(w_bits=8, a_bits=4, kv_bits=4))
        with self.assertRaises(ValueError):
            quarot.parse("quarot_fast")

    def test_rotation_only_variant_changes_nothing(self):
        err, info, _ = self.error("quarot_fp")
        self.assertLess(err, 1e-9)
        self.assertEqual((info["quantized_linears"], info["simulated"]), (0, True))

    def test_fewer_bits_cost_more(self):
        e88, info, model = self.error("quarot_w8a8")
        e84, _, _ = self.error("quarot_w8a4")
        e88kv, info_kv, _ = self.error("quarot_w8a8_kv4")  # a 4-bit KV cache on top of 8-bit linears
        self.assertLess(0, e88)
        self.assertLess(e88, e84)
        self.assertLess(e88, e88kv)
        self.assertLess(e88kv, 1.0)
        self.assertEqual((info["weight_bits"], info["activation_bits"], info["kv_bits"]), (8, 8, None))
        self.assertEqual(info_kv["kv_bits"], 4)
        self.assertEqual(info["quantized_linears"], 2 * 5 + 2)  # q, kv, proj, fc1, fc2 per block; embed; output

    def test_kv_cache_entries_are_on_the_grid_only_with_kv_bits(self):
        from app.robo_jepa.robo_jepa.models.utils import modules
        from experiments.quant import apply_variant
        for variant, quantized in (("quarot_w8a8", False), ("quarot_w8a8_kv8", True)):
            quarot.remove()
            model, x = tiny_predictor(), inputs()
            seen = []
            stock = modules.attention
            modules.attention = lambda q, k, v, *a, **kw: seen.append((q, k, v)) or stock(q, k, v, *a, **kw)
            try:
                apply_variant(model, variant)  # installs its hook on top of the spy
                cached(model, *x)
            finally:
                modules.attention = stock
            _, k, v = seen[-1]
            for t in (k, v):
                levels = t / (t.abs().amax(-1, keepdim=True) / 127)
                on_grid = bool(torch.allclose(levels, levels.round(), atol=1e-6))
                self.assertEqual(on_grid, quantized, variant)

    def test_a_second_unrotated_model_is_left_alone(self):
        """The attention hook acts only inside a rotated model's attention (a cascade's fp16 draft shares the
        process with a quantized target)."""
        from experiments.quant import apply_variant
        plain, x = tiny_predictor(3), inputs()
        ref = cached(plain, *x)
        apply_variant(tiny_predictor(), "quarot_w8a4_kv4")
        self.assertTrue(torch.equal(cached(plain, *x), ref))


if __name__ == "__main__":
    unittest.main()
