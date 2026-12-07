# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Per-operation profile of a predictor call (handoff.md 4.3): every timed region is exclusive of the regions
inside it, so the categories add up to the instrumented total."""
import unittest
from functools import partial

import torch
import torch.nn as nn

from experiments import profile_ops
from experiments.profile_ops import OpTimer


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def tiny_block():
    from app.robo_jepa.robo_jepa.models.utils.modules import Block
    torch.manual_seed(0)
    return Block(dim=96, num_heads=4, num_kv_heads=2, use_rope=True, grid_height=2, grid_width=2, num_views=1,
                 norm_layer=partial(nn.RMSNorm, eps=1e-6), use_qk_norm=True, qk_norm_type="rmsnorm",
                 attn_impl="sdpa", layer_id=0).eval()


class OpTimerTest(unittest.TestCase):
    def test_nested_regions_are_exclusive_and_sum_to_the_root(self):
        clock = FakeClock()
        timer = OpTimer(clock=clock, sync=lambda: None)
        with timer.region("step"):
            clock.t += 1.0
            with timer.region("attention"):
                clock.t += 2.0
                with timer.region("kernel"):
                    clock.t += 4.0
                clock.t += 0.5
            with timer.region("kernel"):
                clock.t += 1.0
        self.assertEqual(timer.seconds, {"step": 1.0, "attention": 2.5, "kernel": 5.0})
        self.assertEqual(timer.calls, {"step": 1, "attention": 1, "kernel": 2})
        self.assertEqual(sum(timer.seconds.values()), 8.5)

    def test_synchronises_at_both_ends_of_every_region(self):
        syncs = []
        timer = OpTimer(clock=FakeClock(), sync=lambda: syncs.append(1))
        with timer.region("a"):
            with timer.region("b"):
                pass
        self.assertEqual(len(syncs), 4)

    def test_module_categories(self):
        block = tiny_block()
        names = {name: profile_ops.category(name, module) for name, module in block.named_modules()}
        self.assertEqual(names["attn.q"], "attention projections (q, kv, proj)")
        self.assertEqual(names["attn.kv"], "attention projections (q, kv, proj)")
        self.assertEqual(names["attn.proj"], "attention projections (q, kv, proj)")
        self.assertEqual(names["mlp.fc1"], "MLP linears")
        self.assertEqual(names["mlp.fc2"], "MLP linears")
        self.assertEqual(names["mlp.act"], "MLP activation")
        for norm in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            self.assertEqual(names[norm], "norms")
        self.assertEqual(names["attn"], "attention glue (positions, reshape, concat)")
        self.assertIsNone(names["mlp"])  # containers whose time is their children's are not timed
        self.assertEqual(profile_ops.category("predictor_embed", nn.Linear(4, 4)), "embedding and output linears")

    def test_quantized_linears_keep_their_category(self):
        from experiments.quant import quantize_model
        block = tiny_block()
        quantize_model(block, "w8a8_fake")
        self.assertEqual(profile_ops.category("mlp.fc1", block.mlp.fc1), "MLP linears")
        self.assertEqual(profile_ops.category("attn.proj", block.attn.proj), "attention projections (q, kv, proj)")

    def test_instrumented_block_output_is_unchanged_and_every_operation_is_counted(self):
        block = tiny_block()
        x = torch.randn(2, 4, 96)
        with torch.no_grad():
            expect = block(x)
        timer = OpTimer(sync=lambda: None)
        undo = profile_ops.instrument(block, timer)
        with torch.no_grad(), timer.region("other (residual adds, token assembly, step bookkeeping)"):
            got = block(x)
        undo()
        self.assertTrue(torch.equal(expect, got))
        self.assertEqual(timer.calls["attention kernel (QK^T, softmax, PV)"], 1)
        self.assertEqual(timer.calls["attention projections (q, kv, proj)"], 3)
        self.assertEqual(timer.calls["MLP linears"], 2)
        self.assertEqual(timer.calls["norms"], 4)
        self.assertEqual(timer.calls["RoPE"], 6)  # depth, height and width slabs of q and k
        self.assertEqual(timer.calls["MLP activation"], 1)
        calls = dict(timer.calls)
        with torch.no_grad():
            block(x)  # undo() restored the stock functions: nothing more is counted
        self.assertEqual(calls, timer.calls)

    def test_knockout_replaces_one_operation_by_a_no_op_and_restores_it(self):
        """The second view, free of timer overhead: the step is timed with one operation removed."""
        block = tiny_block()
        x = torch.randn(2, 4, 96)
        with torch.no_grad():
            expect = block(x)
            for row in profile_ops.KNOCKOUTS:
                undo = profile_ops.knockout(block, row)
                got = block(x)
                undo()
                self.assertEqual(got.shape, expect.shape, row)
                self.assertFalse(torch.equal(got, expect), row)  # the operation really was removed
                self.assertTrue(torch.equal(block(x), expect), row)  # and is back
        with self.assertRaises(ValueError):
            profile_ops.knockout(block, profile_ops.CACHE)  # the cache hands the kernel its keys: not removable

    def test_knockout_saving(self):
        saved = profile_ops.savings(100.0, {"RoPE": 60.0, "norms": 90.0})
        self.assertEqual(saved["RoPE"], {"step_ms_without": 60.0, "saved_ms": 40.0, "saved_share": 0.4})
        self.assertAlmostEqual(saved["norms"]["saved_share"], 0.1)

    def test_table_reports_shares_and_the_gap_to_an_uninstrumented_call(self):
        row = profile_ops.summarise({"MLP linears": 0.6, "norms": 0.2, "RoPE": 0.2}, {"MLP linears": 4}, steps=10,
                                    plain_step_ms=80.0)
        self.assertAlmostEqual(row["instrumented_step_ms"], 100.0)
        self.assertAlmostEqual(row["ms"]["MLP linears"], 60.0)
        self.assertAlmostEqual(row["share"]["MLP linears"], 0.6)
        self.assertAlmostEqual(row["instrumentation_overhead"], 0.25)


if __name__ == "__main__":
    unittest.main()
