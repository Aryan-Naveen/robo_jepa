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

    def test_offline_rotations_alone_preserve_the_function_and_add_no_run_time_transform(self):
        """`online=False`: only the rotations that are fused into weights (residual stream, values). No Hadamard
        runs in the blocks at inference, so a rotated model costs what the unrotated one does."""
        from unittest import mock
        for run in (full, cached):
            model, x = tiny_predictor(), inputs()
            ref = run(model, *x)
            info = quarot.rotate(model, seed=0, online=False)
            with mock.patch.object(quarot, "hadamard_transform", side_effect=AssertionError("run-time Hadamard")), \
                    mock.patch.object(quarot, "run_time_hadamard", side_effect=AssertionError("run-time Hadamard")):
                out = run(model, *x)
            self.assertLess(float((out - ref).abs().max()), 1e-9)
            quarot.remove()
        self.assertFalse(any(isinstance(m, quarot.MixThenLinear) for m in model.modules()))
        self.assertEqual((info["offline_rotations"], info["online_rotations"], info["head_mix_before_proj"],
                          info["hadamard_before_mlp_down_projection"]), (True, False, False, False))
        self.assertTrue(quarot.rotate(tiny_predictor(), seed=0)["online_rotations"])

    def test_online_rotations_alone_preserve_the_function_and_leave_the_residual_stream_alone(self):
        """`offline=False`: only the run-time Hadamards in front of the MLP's down projection and attn.proj, with
        their inverses fused into those two weights. Norm gains, embeddings and the token encoders are untouched."""
        for run in (full, cached):
            model, x = tiny_predictor(), inputs()
            before = {n: p.clone() for n, p in model.named_parameters()}
            ref = run(model, *x)
            info = quarot.rotate(model, seed=0, offline=False)
            self.assertLess(float((run(model, *x) - ref).abs().max()), 1e-9)
            quarot.remove()
        self.assertEqual((info["offline_rotations"], info["online_rotations"], info["residual_rotation"],
                          info["token_encoders_rotated_at_run_time"]), (False, True, None, []))
        self.assertTrue(info["hadamard_before_mlp_down_projection"])
        self.assertFalse(any(isinstance(m, quarot.RotatedOutput) for m in model.modules()))
        self.assertEqual(sum(isinstance(m, quarot.MixThenLinear) for m in model.modules()), 2)  # mlp.fc2
        self.assertEqual(sum(isinstance(m, quarot.ScaledActivation) for m in model.modules()), 2)  # its sign flips
        self.assertEqual([tuple(b.attn._quarot["head_mix"].shape) for b in model.predictor_blocks], [(4, 4)] * 2)
        changed = {n.replace(".linear.", ".") for n, p in model.named_parameters()
                   if not torch.equal(p, before[n.replace(".linear.", ".")])}
        self.assertEqual(changed, {f"predictor_blocks.{i}.{m}" for i in (0, 1) for m in (
            "attn.proj.weight", "mlp.fc2.weight", "attn.kv.weight", "attn.kv.bias")})  # kv: sign flips of the values
        with self.assertRaises(ValueError):
            quarot.rotate(tiny_predictor(), offline=False, online=False)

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

    def test_real_kernel_variant_computes_what_the_simulated_one_does(self):
        """quarot_w8a8_fused: the rotated model's linears run on the int8 kernel (torch._int_mm) instead of its
        floating-point imitation, so the variant has a speed and a memory number; the run-time Hadamards stay in
        floating point. Its output is the simulated quarot_w8a8's."""
        from unittest import mock
        from experiments import kernels, quant
        from experiments.bench import parse_variant
        from experiments.runner import INT8_MODES, QUANT_MODES
        name = "quarot_w8a8_fused"
        self.assertIn(name, QUANT_MODES)
        self.assertIn(name, INT8_MODES)  # FLOP counting off: it would disable the compiled graph
        self.assertFalse(kernels.simulated(name))
        self.assertIn("torch._int_mm", kernels.quant_kernel(name))
        self.assertEqual(parse_variant(name + "+sage", QUANT_MODES), (name, True))
        with mock.patch.object(torch, "_int_mm", side_effect=RuntimeError("no int8 GEMM")):
            self.assertIn("no int8 GEMM", kernels.quant_error(name, device="cpu"))
        kernels.reset()
        x = inputs()
        ref = cached(tiny_predictor(), *x)
        sim_model = tiny_predictor()
        quant.apply_variant(sim_model, "quarot_w8a8")
        sim = cached(sim_model, *x)
        quarot.remove()
        # On the CPU: the same graph uncompiled, and without the half-precision output a GPU caller asks for.
        eager = lambda x2, w, s, b, dtype, in_scale=None: quant._w8a8_linear(x2, w, s, b, x2.dtype, in_scale)  # noqa: E731
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            model = tiny_predictor()
            info = quant.apply_variant(model, name)
            real = cached(model, *x)
        self.assertEqual((info["quantized_linears"], info["weight_bits"], info["activation_bits"], info["kv_bits"],
                          info["simulated"]), (2 * 5 + 2, 8, 8, None, False))
        self.assertIsInstance(model.predictor_blocks[0].mlp.fc1, quant.W8A8FusedLinear)
        self.assertIsInstance(model.predictor_blocks[0].mlp.fc2.linear, quant.W8A8FusedLinear)  # behind its Hadamard
        quantization_error = float((sim - ref).abs().mean())
        self.assertGreater(quantization_error, 0)
        self.assertLess(float((real - sim).abs().mean()), quantization_error / 20)
        for bad in ("quarot_w8a4_fused", "quarot_w8a8_kv8_fused", "quarot_fp_fused"):  # no kernel for these
            with self.assertRaises(ValueError):
                quant.apply_variant(tiny_predictor(), bad)

    def test_query_and_key_hadamards_run_only_where_something_rounds_them(self):
        """Rotating queries and keys by the same matrix leaves q k^T unchanged; it only matters to a quantized KV
        cache. The real-kernel variant has none, so it skips both transforms (the key one would run over the whole
        cache at every step); the simulated variants keep them, as in the numbers already reported."""
        from unittest import mock
        from experiments import quant
        x = inputs()
        for variant, rotated in (("quarot_w8a8", True), ("quarot_w8a8_kv8", True), ("quarot_w8a8_fused", False)):
            quarot.remove()
            model = tiny_predictor()
            eager = lambda x2, w, s, b, dtype, in_scale=None: quant._w8a8_linear(x2, w, s, b, x2.dtype, in_scale)  # noqa: E731
            with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
                info = quant.apply_variant(model, variant)
                self.assertEqual(info["query_key_rotation"], rotated, variant)
                self.assertEqual([b.attn._quarot["rotate_qk"] for b in model.predictor_blocks], [rotated] * 2)
                if rotated:
                    continue
                with mock.patch.object(quarot, "hadamard_transform", wraps=quarot.hadamard_transform) as counted:
                    skipped = cached(model, *x)
                    without = counted.call_count
                    for block in model.predictor_blocks:
                        block.attn._quarot["rotate_qk"] = True
                    with_qk = cached(model, *x)
                    self.assertGreater(counted.call_count - without, without)  # two more per attention call
            self.assertLess(float((skipped - with_qk).abs().max() / with_qk.abs().max()), 1e-9)

    def test_offline_variants_run_the_linears_directly(self):
        """quarot_w8a8_offline (simulated) and quarot_w8a8_fused_offline (int8 kernel): the fused rotations only.
        Every quantized linear is called directly, with no Hadamard in front of mlp.fc2 or attn.proj."""
        from unittest import mock
        from experiments import kernels, quant
        from experiments.bench import parse_variant
        from experiments.runner import INT8_MODES, QUANT_MODES
        for name, simulated in (("quarot_w8a8_offline", True), ("quarot_w8a8_fused_offline", False)):
            self.assertIn(name, QUANT_MODES)
            self.assertIn(name, INT8_MODES)
            self.assertEqual(kernels.simulated(name), simulated)
            self.assertEqual(parse_variant(name + "+sage", QUANT_MODES), (name, True))
        self.assertIn("torch._int_mm", kernels.quant_kernel("quarot_w8a8_fused_offline"))
        x = inputs()
        ref = cached(tiny_predictor(), *x)
        sim_model = tiny_predictor()
        sim_info = quant.apply_variant(sim_model, "quarot_w8a8_offline")
        sim = cached(sim_model, *x)
        quarot.remove()
        eager = lambda x2, w, s, b, dtype, in_scale=None: quant._w8a8_linear(x2, w, s, b, x2.dtype, in_scale)  # noqa: E731
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager), \
                mock.patch.object(quarot, "hadamard_transform", side_effect=AssertionError("run-time Hadamard")):
            model = tiny_predictor()
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            info = quant.apply_variant(model, "quarot_w8a8_fused_offline")
            with mock.patch.object(quarot, "hadamard_transform", side_effect=AssertionError("run-time Hadamard")), \
                    mock.patch.object(quarot, "run_time_hadamard", side_effect=AssertionError("run-time Hadamard")):
                real = cached(model, *x)
        for i, expect in ((sim_info, True), (info, False)):
            self.assertEqual((i["quantized_linears"], i["online_rotations"], i["query_key_rotation"], i["simulated"]),
                             (2 * 5 + 2, False, False, expect))
        block = model.predictor_blocks[0]
        self.assertIsInstance(block.mlp.fc2, quant.W8A8FusedLinear)
        self.assertIsInstance(block.attn.proj, quant.W8A8FusedLinear)
        quantization_error = float((sim - ref).abs().mean())
        self.assertGreater(quantization_error, 0)
        self.assertLess(float((real - sim).abs().mean()), quantization_error / 20)
        with self.assertRaises(ValueError):  # a quantized KV cache needs the run-time query / key rotation
            quant.apply_variant(tiny_predictor(), "quarot_w8a8_kv8_offline")

    def calibration(self, model, x):
        import tempfile
        from experiments.smoothquant import collect_act_stats
        stats = collect_act_stats(model, lambda: cached(model, *x))
        f = tempfile.NamedTemporaryFile(suffix=".pt")
        torch.save(stats, f.name)
        self.addCleanup(f.close)
        return f.name

    def test_smoothing_then_rotation_computes_the_released_function(self):
        """`_smooth`: SmoothQuant's scaling in the released basis, then the rotations on the scaled weights. Without
        rounding both are exact, with and without the run-time transforms."""
        from experiments import quant
        x = inputs()
        for variant in ("quarot_fp_smooth", "quarot_fp_smooth_offline"):
            quarot.remove()
            model = tiny_predictor()
            with torch.no_grad():  # outlier channels, so the scales are far from one
                for block in model.predictor_blocks:
                    block.norm1.weight[[3, 17]] *= 30
                    block.attn.kv.weight[-5:] *= 20  # value rows: what attn.proj reads
            ref = cached(model, *x)
            info = quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=self.calibration(model, x))
            self.assertEqual((info["smoothed_linears"], info["quantized_linears"], info["online_rotations"]),
                             (2 * 4 + 1, 0, not variant.endswith("offline")))
            self.assertLess(float((cached(model, *x) - ref).abs().max() / ref.abs().max()), 1e-9, variant)

    def test_after_rotation_the_smoothing_survives_only_in_front_of_attn_proj(self):
        """QuaRot folds each norm's gain into the linears that read it, which is where SmoothQuant put its scale:
        W diag(s) diag(g / s) Q = W diag(g) Q. So q, kv's query/key rows, fc1 and the output projection are the
        rotated model's; the V -> attn.proj scale, which sits in weights on both sides, remains."""
        from experiments import quant
        x = inputs()
        plain, both = tiny_predictor(), tiny_predictor()
        calib = self.calibration(both, x)
        quant.apply_variant(plain, "quarot_fp_offline")
        quarot.remove()
        quant.apply_variant(both, "quarot_fp_smooth_offline", smooth_alpha=0.5, calib_stats=calib)
        a, b = plain.predictor_blocks[0], both.predictor_blocks[0]

        def same(u, v):
            return float((u - v).abs().max() / u.abs().max()) < 1e-6  # the scales are held in single precision

        self.assertTrue(same(a.attn.q.weight, b.attn.q.weight))
        self.assertTrue(same(a.mlp.fc1.weight, b.mlp.fc1.weight))
        self.assertTrue(same(a.mlp.fc2.weight, b.mlp.fc2.weight))
        self.assertTrue(same(plain.predictor_proj.weight, both.predictor_proj.weight))
        self.assertFalse(same(a.attn.proj.weight, b.attn.proj.weight))
        self.assertFalse(same(a.attn.kv.weight, b.attn.kv.weight))  # its value rows carry 1 / s

    def test_smoothed_variants_are_registered_and_ask_for_calibration_statistics(self):
        from experiments import kernels
        from experiments.bench import parse_variant
        from experiments.runner import INT8_MODES, QUANT_MODES, ladder, parser
        for name, simulated in (("quarot_w8a8_smooth", True), ("quarot_w8a8_smooth_offline", True),
                                ("quarot_w8a8_smooth_fused", False), ("quarot_w8a8_smooth_fused_offline", False)):
            self.assertIn(name, QUANT_MODES)
            self.assertIn(name, INT8_MODES)
            self.assertEqual(kernels.simulated(name), simulated)
            self.assertEqual(parse_variant(name + "+sage", QUANT_MODES), (name, True))
            c = ladder(parser().parse_args(["run", "--preset", "legacy", "--output", "/tmp/quarot-test",
                                            "--model-size", "1b", "--quant", name]))[0]
            self.assertTrue(c["calib_stats"].endswith("experiments/calib/droid_1b.pt"), name)
            self.assertEqual(c["smooth_alpha"], 0.7)
        # -> (bits, SmoothQuant (offline, online), int8 kernel, QuaRot offline, QuaRot online)
        self.assertEqual(quarot.split("quarot_w8a8_smooth_fused_offline"), ("quarot_w8a8", (True, False), True, True, False))
        self.assertEqual(quarot.split("quarot_w8a8_smoothboth_fused"), ("quarot_w8a8", (True, True), True, True, True))
        self.assertEqual(quarot.split("quarot_w8a8_fused_online"), ("quarot_w8a8", (False, False), True, False, True))
        self.assertEqual(quarot.split("quarot_w8a8_kv8"), ("quarot_w8a8_kv8", (False, False), False, True, True))

    def test_smoothed_real_kernel_variants_compute_what_their_simulations_do(self):
        from unittest import mock
        from experiments import quant
        x = inputs()
        eager = lambda x2, w, s, b, dtype, in_scale=None: quant._w8a8_linear(x2, w, s, b, x2.dtype, in_scale)  # noqa: E731
        ref = cached(tiny_predictor(), *x)
        for suffix in ("", "_offline"):
            outs = []
            for variant in ("quarot_w8a8_smooth" + suffix, "quarot_w8a8_smooth_fused" + suffix):
                quarot.remove()
                model = tiny_predictor()
                with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
                    info = quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=self.calibration(model, x))
                    outs.append(cached(model, *x))
                self.assertEqual((info["smoothed_linears"], info["quantized_linears"]), (9, 12))
            quantization_error = float((outs[0] - ref).abs().mean())
            self.assertGreater(quantization_error, 0)
            self.assertLess(float((outs[1] - outs[0]).abs().mean()), quantization_error / 20)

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
