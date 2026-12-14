# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""W8A4 and the other simulated bit widths: 8-bit weights per output channel, activations per token, symmetric and
dynamic, computed in floating point (accuracy only; no kernel, no speed or memory number)."""
import unittest

import torch
import torch.nn as nn

from experiments import kernels, quant
from experiments.runner import INT8_MODES, QUANT_MODES


class SimulatedBitsTest(unittest.TestCase):
    def test_activation_grid_has_two_to_the_bits_levels_per_token(self):
        torch.manual_seed(0)
        x = torch.randn(5, 64)
        for bits in (4, 8):
            y = quant.fake_quant_per_token(x, bits)
            qmax = 2 ** (bits - 1) - 1
            scale = x.abs().amax(1, keepdim=True) / qmax
            levels = y / scale
            self.assertTrue(torch.allclose(levels, levels.round(), atol=1e-4))
            self.assertLessEqual(float(levels.abs().max()), qmax + 1e-4)
            self.assertLessEqual(float((y - x).abs().max() / scale.max()), 0.5 + 1e-4)  # at most half a step
            self.assertTrue(torch.allclose(y.abs().amax(1), x.abs().amax(1)))  # the largest entry is exact

    def test_four_bit_activations_lose_more_than_eight(self):
        torch.manual_seed(0)
        lin = nn.Linear(64, 32)
        x = torch.randn(7, 3, 64)
        ref = lin(x)
        err = {a: float((quant.FakeQuantLinear(lin, 8, a)(x) - ref).abs().mean()) for a in (4, 8, 16)}
        self.assertLess(err[16], err[8])
        self.assertLess(8 * err[8], err[4])  # 16 times fewer levels

    def test_w8a8_simulation_is_the_existing_fake_layer(self):
        torch.manual_seed(0)
        lin = nn.Linear(64, 32)
        x = torch.randn(4, 9, 64)
        self.assertTrue(torch.allclose(quant.FakeQuantLinear(lin, 8, 8)(x), quant.W8A8FakeLinear(lin)(x), atol=1e-6))

    def test_output_keeps_shape_and_dtype(self):
        lin = nn.Linear(16, 8)
        y = quant.FakeQuantLinear(lin, 8, 4)(torch.randn(2, 3, 16, dtype=torch.float64))
        self.assertEqual((tuple(y.shape), y.dtype), ((2, 3, 8), torch.float64))

    def test_simulation_is_not_degraded_by_the_callers_autocast(self):
        """The planner runs under half-precision autocast; the simulated arithmetic stays in fp32, so its error is
        the rounding of the grid and nothing else."""
        torch.manual_seed(0)
        lin = nn.Linear(64, 32)
        layer = quant.FakeQuantLinear(lin, 8, 4)
        x = torch.randn(4, 9, 64)
        ref = layer(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = layer(x.to(torch.bfloat16).float())  # the same values a bf16 caller would hand over
            again = layer(x)
        self.assertTrue(torch.equal(again, ref))
        self.assertEqual(got.dtype, torch.float32)

    def test_variants_are_registered_as_simulated(self):
        for name in ("w8a4_fake", "w8a4_smooth"):
            self.assertIn(name, QUANT_MODES)
            self.assertIn(name, INT8_MODES)  # FLOP counting off, like the other int8 variants
            self.assertTrue(kernels.simulated(name))
            self.assertIsNone(kernels.quant_error(name, device="cpu"))
            self.assertIn("simulated", kernels.quant_kernel(name))
        self.assertFalse(kernels.simulated("w8a8_smooth"))

    def test_four_bit_weight_variants_are_registered_and_round_the_weights_to_sixteen_levels(self):
        """W4A8 and W4A4 (the usual low-bit settings: the weights go to 4 bits) are accepted by run and bench, and a
        4-bit weight really has at most 16 levels per output channel (no silent fall-back to 8 bits)."""
        from experiments import quarot
        from experiments.bench import parse_variant
        for name in ("w4a8_fake", "w4a8_smooth", "w4a4_fake", "w4a4_smooth", "quarot_w4a8", "quarot_w4a4"):
            self.assertIn(name, QUANT_MODES)
            self.assertIn(name, INT8_MODES)
            self.assertTrue(kernels.simulated(name))
            self.assertIsNone(kernels.quant_error(name, device="cpu"))
            self.assertEqual(parse_variant(name + "+sage", QUANT_MODES), (name, True))
        self.assertEqual(quarot.parse("quarot_w4a8"), dict(w_bits=4, a_bits=8, kv_bits=None))
        self.assertEqual(quarot.parse("quarot_w4a4"), dict(w_bits=4, a_bits=4, kv_bits=None))  # keys, values not rounded
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 8))
        released = model[0].weight.data.clone()
        info = quant.apply_variant(model, "w4a8_fake")
        self.assertEqual((info["weight_bits"], info["activation_bits"], info["simulated"]), (4, 8, True))
        self.assertEqual((model[0].w_bits, model[0].a_bits), (4, 8))
        levels = [len(torch.unique(row)) for row in model[0].weight]
        self.assertLessEqual(max(levels), 16)
        self.assertGreater(max(levels), 8)  # and not fewer bits than asked for
        eight = quant.fake_quant_per_channel(released, 8)
        self.assertGreater(float((model[0].weight - released).abs().mean()), 4 * float((eight - released).abs().mean()))

    def test_embed_suffix_sets_the_bits_of_the_input_layer_only(self):
        """`<variant>_e<bits>`: the predictor's input embedding reads the encoder features, which no method
        reshapes; its activations can be kept at more bits (16 = floating point) than the rest."""
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.predictor_embed = nn.Linear(16, 8)
                self.other = nn.Linear(8, 8)
        self.assertEqual(quant.split_embed_bits("quarot_w8a4_kv4_e8"), ("quarot_w8a4_kv4", 8))
        self.assertEqual(quant.split_embed_bits("w8a4_smooth"), ("w8a4_smooth", None))
        model = Toy()
        info = quant.apply_variant(model, "w8a4_fake_e16")
        self.assertEqual((model.predictor_embed.a_bits, model.other.a_bits), (16, 4))
        self.assertEqual((model.predictor_embed.w_bits, model.other.w_bits), (8, 8))
        self.assertEqual(info["embed_activation_bits"], 16)
        self.assertTrue(kernels.simulated("w8a4_fake_e16"))
        self.assertTrue(kernels.simulated("w8a8_fake_e16"))
        with self.assertRaises(ValueError):  # only the simulated layers have a bit width to set
            quant.apply_variant(Toy(), "w8a8_fused_e16")

    def test_bench_accepts_the_embed_suffix_on_simulated_variants(self):
        from experiments.bench import parse_variant
        self.assertEqual(parse_variant("w8a4_smooth_e8", QUANT_MODES), ("w8a4_smooth_e8", False))
        with self.assertRaises(ValueError):
            parse_variant("fp16_e8", QUANT_MODES)
        with self.assertRaises(ValueError):
            parse_variant("w9a9_fake_e8", QUANT_MODES)

    def test_apply_variant_w8a4(self):
        model = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8))
        info = quant.apply_variant(model, "w8a4_fake")
        self.assertEqual(info["quantized_linears"], 2)
        self.assertEqual((info["weight_bits"], info["activation_bits"], info["simulated"]), (8, 4, True))
        self.assertIsInstance(model[0], quant.FakeQuantLinear)
        self.assertEqual((model[0].w_bits, model[0].a_bits), (8, 4))

    def test_smoothquant_scaling_then_w8a4(self):
        """w8a4_smooth = the SmoothQuant fold of w8a8_smooth, then simulated W8A4 instead of the int8 kernel."""
        from functools import partial
        from app.robo_jepa.robo_jepa.models.utils.modules import Block
        torch.manual_seed(0)
        block = Block(dim=96, num_heads=4, num_kv_heads=2, use_rope=True, grid_height=2, grid_width=2, num_views=1,
                      norm_layer=partial(nn.RMSNorm, eps=1e-6), use_qk_norm=True, qk_norm_type="rmsnorm",
                      attn_impl="sdpa", layer_id=0).eval()
        x = torch.randn(2, 4, 96)
        x[..., 5] *= 30  # an outlier channel, the case SmoothQuant is for
        with torch.no_grad():
            ref = block(x)
        from experiments.smoothquant import collect_act_stats
        stats = collect_act_stats(block, lambda: block(x))
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save(stats, f.name)
            info = quant.apply_variant(block, "w8a4_smooth", smooth_alpha=0.5, calib_stats=f.name)
        self.assertEqual((info["smoothed_linears"], info["quantized_linears"], info["activation_bits"]), (4, 5, 4))  # q, kv, proj, fc1 folded; the GELU MLP's fc2 is not foldable
        with torch.no_grad():
            got = block(x)
        self.assertLess(float((got - ref).abs().mean() / ref.abs().mean()), 0.5)


if __name__ == "__main__":
    unittest.main()
