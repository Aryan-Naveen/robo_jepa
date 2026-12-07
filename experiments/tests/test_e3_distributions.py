# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Tensor distributions before and after SmoothQuant / QuaRot (experiments/distributions.py)."""
import unittest
from functools import partial

import torch
import torch.nn as nn

from experiments import distributions as D


def tiny_block():
    from app.robo_jepa.robo_jepa.models.utils.modules import Block
    torch.manual_seed(0)
    return Block(dim=96, num_heads=4, num_kv_heads=2, use_rope=True, grid_height=2, grid_width=2, num_views=1,
                 norm_layer=partial(nn.RMSNorm, eps=1e-6), use_qk_norm=True, qk_norm_type="rmsnorm",
                 attn_impl="sdpa", layer_id=0).eval()


class TensorStatsTest(unittest.TestCase):
    def test_running_statistics_match_the_whole_tensor(self):
        torch.manual_seed(0)
        a, b = torch.randn(3, 5, 16), torch.randn(2, 5, 16) * 3
        a[..., 4] *= 50  # an outlier channel
        stats = D.TensorStats()
        stats.add(a)
        stats.add(b)
        rows = torch.cat([a.reshape(-1, 16), b.reshape(-1, 16)])
        out = stats.summary()
        self.assertTrue(torch.allclose(torch.tensor(out["channel_absmax"]), rows.abs().amax(0), atol=1e-5))
        self.assertAlmostEqual(out["peak_to_rms"], float((rows.abs().amax(1) / rows.pow(2).mean(1).sqrt()).mean()),
                               places=4)
        self.assertAlmostEqual(out["kurtosis"], float(rows.pow(4).mean() / rows.pow(2).mean() ** 2), places=3)
        self.assertAlmostEqual(out["channel_max_over_median"],
                               float(rows.abs().amax(0).max() / rows.abs().amax(0).median()), places=3)
        self.assertEqual(out["tokens"], 25)

    def test_share_of_entries_a_4_bit_grid_rounds_to_zero(self):
        row = torch.tensor([[14.0, 0.4, 0.6, -0.2, 0.0, 7.0, -0.9, 1.0]])  # step = 14 / 7 = 2: below 1 rounds to 0
        stats = D.TensorStats()
        stats.add(row)
        self.assertAlmostEqual(stats.summary()["zero_at_4_bits"], 5 / 8)

    def test_outlier_channel_raises_every_measure(self):
        torch.manual_seed(0)
        flat, spiky = torch.randn(64, 32), torch.randn(64, 32)
        spiky[:, 3] *= 40
        a, b = D.TensorStats(), D.TensorStats()
        a.add(flat)
        b.add(spiky)
        for key in ("peak_to_rms", "kurtosis", "channel_max_over_median", "zero_at_4_bits"):
            self.assertLess(a.summary()[key], b.summary()[key], key)


class CaptureTest(unittest.TestCase):
    def test_linear_capture_records_inputs_weights_and_simulated_output_error(self):
        block = tiny_block()
        x = torch.randn(2, 4, 96)
        with torch.no_grad():
            ref = block(x)
        capture = D.LinearCapture(block)
        with torch.no_grad():
            got = block(x)
        capture.remove()
        self.assertTrue(torch.equal(ref, got))  # observing does not change the forward
        report = capture.report()
        self.assertEqual(sorted(report), ["attn.kv", "attn.proj", "attn.q", "mlp.fc1", "mlp.fc2"])
        fc1 = report["mlp.fc1"]
        self.assertEqual(fc1["kind"], "mlp.fc1")
        self.assertEqual(fc1["input"]["tokens"], 8)
        self.assertEqual(len(fc1["input"]["channel_absmax"]), 96)
        self.assertGreater(fc1["weight"]["column_max_over_median"], 1.0)
        self.assertGreater(fc1["weight"]["row_max_over_median"], 1.0)
        self.assertLess(0, fc1["output_error"]["w8a8"])
        self.assertLess(fc1["output_error"]["w8a8"], fc1["output_error"]["w8a4"])
        self.assertLess(fc1["output_error"]["w8a4"], 1.0)

    def test_attention_capture_sees_what_the_kernel_gets(self):
        block = tiny_block()
        x = torch.randn(2, 4, 96)
        capture = D.AttentionCapture()
        with torch.no_grad():
            block(x)
        capture.remove()
        report = capture.report()
        self.assertEqual(sorted(report), ["keys", "kv_error", "output", "queries", "values"])
        self.assertEqual(report["queries"]["tokens"], 2 * 4 * 4)  # batch x query heads x tokens
        self.assertEqual(report["keys"]["tokens"], 2 * 2 * 4)     # batch x key/value heads x tokens
        self.assertLess(0, report["kv_error"]["kv8"])
        self.assertLess(report["kv_error"]["kv8"], report["kv_error"]["kv4"])

    def test_layer_kind(self):
        self.assertEqual(D.kind("predictor_blocks.3.attn.proj.linear"), "attn.proj")
        self.assertEqual(D.kind("predictor_blocks.3.mlp.fc2.linear"), "mlp.fc2")
        self.assertEqual(D.kind("predictor_blocks.0.attn.kv"), "attn.kv")
        self.assertEqual(D.kind("predictor_embed"), "predictor_embed")

    def test_by_kind_takes_the_median_over_layers(self):
        report = {f"predictor_blocks.{i}.mlp.fc1": {"kind": "mlp.fc1", "input": {"peak_to_rms": float(i)},
                                                     "weight": {}, "output_error": {"w8a4": 0.1 * i}}
                  for i in range(5)}
        table = D.by_kind(report)
        self.assertEqual(table["mlp.fc1"]["layers"], 5)
        self.assertAlmostEqual(table["mlp.fc1"]["input.peak_to_rms"], 2.0)
        self.assertAlmostEqual(table["mlp.fc1"]["output_error.w8a4"], 0.2)


class FigureLabelTest(unittest.TestCase):
    def test_colliding_end_labels_are_moved_apart_and_others_left_alone(self):
        from experiments.plot_distributions import spread
        self.assertEqual(spread([10.0, 50.0, 90.0], 9.0), [10.0, 50.0, 90.0])
        moved = spread([40.0, 41.0, 80.0], 9.0)
        self.assertGreaterEqual(moved[1] - moved[0], 9.0 - 1e-9)
        self.assertAlmostEqual(sum(moved), 40.0 + 41.0 + 80.0)  # as a group they stay centred on their lines
        self.assertGreaterEqual(moved[2] - moved[1], 9.0 - 1e-9)


class EndToEndTest(unittest.TestCase):
    def test_three_methods_on_a_toy_predictor_and_their_figures(self):
        """Released, SmoothQuant and QuaRot give the same outputs and different tensors; the figures are drawn."""
        import json
        import tempfile
        from pathlib import Path
        from experiments import plot_distributions
        from experiments.smoothquant import collect_act_stats
        from experiments.tests.test_e3_quarot import full, inputs, tiny_predictor
        x = inputs()
        outputs, results = {}, {}
        stats = collect_act_stats(tiny_predictor(), lambda: None)
        base = tiny_predictor()
        stats = collect_act_stats(base, lambda: full(base, *x))
        for method in ("released", "smoothquant", "quarot"):
            model = tiny_predictor()
            attention = D.prepare(model, method, stats, alpha=0.5)
            linear = D.LinearCapture(model, sample_layers=["predictor_blocks.0.", "predictor_blocks.1."])
            outputs[method] = full(model, *x)
            results[method] = D.finish(linear, attention)
            results[method]["holdout_l1"] = 0.0
        for method in ("smoothquant", "quarot"):
            self.assertLess(float((outputs[method] - outputs["released"]).abs().max()), 1e-8, method)
        peak = {m: r["linear_by_kind"]["mlp.fc2"]["input.peak_to_rms"] for m, r in results.items()}
        self.assertLess(peak["quarot"], peak["released"])  # the Hadamard in front of fc2 flattens the GELU output
        self.assertIn("| mlp.fc2 (2) | quarot |", D.markdown(results))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.json"
            path.write_text(json.dumps({"settings": "toy · test", "results": results}))
            plot_distributions.main([str(path)])
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("*.png")),
                             ["toy_attention.png", "toy_linear_error.png", "toy_linear_inputs.png",
                              "toy_token_histograms.png"])


if __name__ == "__main__":
    unittest.main()
