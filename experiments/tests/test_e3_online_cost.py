# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""What each run-time step of an online variant costs (experiments/online_cost.py): every step can be replaced by a
no-op of the right shape and put back."""
import tempfile
import unittest
from unittest import mock

import torch

from experiments import kernels, online_cost, quant, quarot, smoothquant
from experiments.tests.test_e3_quarot import cached, inputs
from experiments.tests.test_e3_w8a8_grid import eager, outlier_predictor


class OnlineCostTest(unittest.TestCase):
    def tearDown(self):
        quarot.remove()
        kernels.reset()

    def build(self, variant):
        x = inputs()
        model = outlier_predictor()
        stats = smoothquant.collect_act_stats(model, lambda: cached(model, *x))
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save(stats, f.name)
            quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=f.name)
        return model, x

    def test_the_run_time_steps_of_each_variant(self):
        expected = {"w8a8_fused": [], "w8a8_smooth": [], "w8a8_smoothon": ["scale"], "w8a8_smoothboth": ["scale"],
                    "quarot_w8a8_fused_offline": ["token_rotation"],
                    "quarot_w8a8_fused_online": ["hadamard", "activation_signs", "head_mix"],
                    "quarot_w8a8_fused": ["hadamard", "activation_signs", "head_mix", "token_rotation"]}
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            for variant, steps in expected.items():
                quarot.remove()
                model, _ = self.build(variant)
                self.assertEqual(online_cost.steps(model), steps, variant)

    def test_a_knocked_out_step_changes_the_output_and_is_restored(self):
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            for variant in ("quarot_w8a8_smoothon_fused", "w8a8_smoothboth"):
                quarot.remove()
                model, x = self.build(variant)
                ref = cached(model, *x)
                for step in online_cost.steps(model):
                    undo = online_cost.knockout(model, step)
                    self.assertFalse(torch.equal(cached(model, *x), ref), (variant, step))
                    undo()
                    self.assertTrue(torch.equal(cached(model, *x), ref), (variant, step))

    def test_knock_outs_also_work_where_the_steps_share_one_compiled_graph(self):
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager), \
                mock.patch.object(quarot, "_use_compiled", lambda t: True), \
                mock.patch.object(quarot, "_fc2_graph_compiled", quarot._fc2_graph), \
                mock.patch.object(quarot, "_head_mix_compiled", quarot._head_mix):
            model, x = self.build("quarot_w8a8_smoothon_fused")
            ref = cached(model, *x)
            self.assertEqual(online_cost.steps(model), ["hadamard", "activation_signs", "head_mix", "token_rotation"])
            for step in online_cost.steps(model) + ["all"]:
                undo = online_cost.knockout(model, step)
                self.assertFalse(torch.equal(cached(model, *x), ref), step)
                undo()
                self.assertTrue(torch.equal(cached(model, *x), ref), step)

    def test_measurements_are_interleaved_so_drift_does_not_look_like_a_cost(self):
        """plain, without step 1, without step 2, ..., plain, ...: each configuration is timed `repeats` times in
        turn on the same loaded model; the median and the range are reported."""
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            model, _ = self.build("quarot_w8a8_fused_online")
        seen = []

        def clock():
            state = (model.predictor_blocks[0].attn._quarot["head_mix"] is None,
                     model.predictor_blocks[0].mlp.act.skip_signs)
            seen.append(state)
            return 100.0 + len(seen)  # a steady drift
        got = online_cost.measure(model, clock, repeats=3)
        self.assertEqual(seen[:5], [(False, False), (False, False), (False, True), (True, False), (True, True)])
        self.assertEqual(len(seen), 3 * 5)  # plain, hadamard, activation_signs, head_mix, all
        self.assertEqual(got["plain"]["ms"], 106.0)
        self.assertEqual(got["plain"]["range"], [101.0, 111.0])
        self.assertEqual(sorted(got["without"]), ["activation_signs", "all", "hadamard", "head_mix"])
        self.assertEqual(got["without"]["hadamard"]["ms"], 107.0)
        self.assertEqual(seen[-1], (True, True))
        self.assertFalse(model.predictor_blocks[0].attn._quarot["head_mix"] is None)  # restored

    def test_table(self):
        rows = [{"variant": "fp16", "step_ms": 100.0, "range": [99.5, 100.5], "steps": [], "without": {}},
                {"variant": "quarot_w8a8_fused", "step_ms": 130.0, "range": [129.0, 131.5],
                 "steps": ["hadamard", "head_mix"],
                 "without": {"hadamard": {"ms": 110.0, "range": [109.0, 111.0]},
                             "head_mix": {"ms": 127.0, "range": [126.0, 128.0]},
                             "all": {"ms": 106.0, "range": [105.0, 107.0]}}}]
        text = online_cost.table(rows)
        self.assertIn("| quarot_w8a8_fused | 130.0 (129.0-131.5) |", text)
        self.assertIn("hadamard 20.0 ms (15.4%)", text)
        self.assertIn("all 24.0 ms (18.5%)", text)
        self.assertIn("| fp16 | 100.0 (99.5-100.5) | none |", text)


if __name__ == "__main__":
    unittest.main()
