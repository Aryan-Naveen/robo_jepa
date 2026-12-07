# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""A variant whose kernel does not exist on the machine stops the run or is written as unavailable; it is never
replaced by another kernel silently (handoff.md, section 5)."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments import kernels, sage_attn


def boom(*args, **kwargs):
    raise RuntimeError("PassManager::run failed\nlong compiler dump")


class KernelAvailabilityTest(unittest.TestCase):
    def tearDown(self):
        sage_attn.remove()
        kernels.reset()

    def test_simulated_and_floating_point_variants_need_no_kernel(self):
        for quant in ("none", "fp16", "w8a16", "w8a8_fake"):
            self.assertIsNone(kernels.quant_error(quant, device="cpu"))
        self.assertIsNone(kernels.attn_error("sdpa", device="cpu"))

    def test_int8_kernel_failure_is_reported_with_its_first_line(self):
        with mock.patch.object(torch, "_int_mm", boom):
            reason = kernels.quant_error("w8a8", device="cpu")
        self.assertIn("PassManager::run failed", reason)
        self.assertNotIn("long compiler dump", reason)
        with mock.patch.object(torch, "_int_mm", boom), self.assertRaises(kernels.KernelUnavailable) as raised:
            kernels.require("w8a8", "sdpa", device="cpu")
        self.assertIn("w8a8", str(raised.exception))

    def test_sage_apply_stops_when_its_kernel_does_not_run(self):
        from app.robo_jepa.robo_jepa.models.utils import modules
        stock = modules.attention
        with mock.patch.object(kernels, "_sage_probe", boom), self.assertRaises(kernels.KernelUnavailable) as raised:
            sage_attn.apply(device="cpu")
        self.assertIn("SageAttention", str(raised.exception))
        self.assertIs(modules.attention, stock)  # nothing was patched: no half-applied state

    def test_sage_never_substitutes_for_an_unsupported_head_dim(self):
        with mock.patch.object(kernels, "_sage_probe", lambda device: None):
            sage_attn.apply(device="cpu")
        q = torch.zeros(1, 2, 4, 48)  # head dim 48: the kernel does not exist for it
        with self.assertRaises(kernels.KernelUnavailable):
            sage_attn._attention(q, q, q, None)

    def test_sage_counts_call_shapes_it_cannot_take_with_the_reason(self):
        calls = []
        with mock.patch.object(kernels, "_sage_probe", lambda device: None), \
                mock.patch.object(sage_attn, "_orig", lambda *a, **k: calls.append(k) or "stock"):
            sage_attn.apply(device="cpu")
            q = torch.zeros(1, 2, 4, 64)
            self.assertEqual(sage_attn._attention(q, q, q, torch.ones(4, 4, dtype=torch.bool)), "stock")
            self.assertEqual(sage_attn._attention(q, q, q, None, is_causal=True), "stock")
            self.assertEqual(sage_attn.STATS["fallback"], 2)
            self.assertEqual(sage_attn.STATS["fallback_reasons"], {"mask": 1, "causal": 1})
            self.assertEqual(sage_attn.used(), "sage + stock (2 of 2 calls stock: causal 1, mask 1)")
            with mock.patch.dict(os.environ, {"EXPERIMENT_ATTN_STRICT": "1"}), \
                    self.assertRaises(kernels.KernelUnavailable):
                sage_attn._attention(q, q, q, None, is_causal=True)

    def test_trial_record_names_the_kernels_requested_and_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            kernels.note(quant="w8a8_fused", attn="sdpa")
            kernels.write(Path(tmp))
            record = json.loads((Path(tmp) / "kernels.json").read_text())
        self.assertEqual((record["quant_requested"], record["attn_requested"]), ("w8a8_fused", "sdpa"))
        self.assertEqual(record["attn_used"], "sdpa")
        self.assertIn("torch._int_mm", record["quant_kernel"])
        for key in ("torch", "cuda", "rocm", "gpu"):
            self.assertIn(key, record)

    def test_trial_record_lists_every_model_of_a_cascade(self):
        """The planner applies a variant to the target first and to a cascade's draft second."""
        kernels.note(quant="w8a8_smooth")
        kernels.note(quant="fp16")
        record = kernels.record()
        self.assertEqual(record["quant_requested"], "w8a8_smooth")
        self.assertEqual(record["quant_by_model"], ["w8a8_smooth", "fp16"])

    def test_apply_variant_checks_the_kernel_before_touching_the_model(self):
        from experiments.quant import apply_variant
        model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        with mock.patch.object(kernels, "quant_error", lambda quant, device=None: "no int8 GEMM here"), \
                mock.patch.object(kernels, "_probe_device", lambda: "cuda"), \
                self.assertRaises(kernels.KernelUnavailable):
            apply_variant(model, "w8a8")
        self.assertIsInstance(model[0], torch.nn.Linear)


class BenchUnavailableRowTest(unittest.TestCase):
    def test_table_keeps_an_unavailable_variant_as_a_row(self):
        from experiments.bench import table
        ref = {"variant": "fp16", "step_ms": 120.0, "peak_mem_mb": 9000.0, "kv_cache_mb": 6000.0,
               "predictor_mb": 1950.0}
        gone = {"variant": "fp16+sage", "unavailable": "SageAttention kernel does not run here: PassManager::run failed"}
        text = table([ref, gone], ref)
        row = [line for line in text.splitlines() if line.startswith("| fp16+sage")][0]
        self.assertIn("unavailable", row)
        self.assertIn("PassManager::run failed", row)
        self.assertEqual(row.count("|"), text.splitlines()[0].count("|"))

    def test_simulated_variant_gets_an_error_and_no_speed_or_memory(self):
        from experiments.bench import table
        ref = {"variant": "fp16", "step_ms": 120.0, "peak_mem_mb": 9000.0, "kv_cache_mb": 6000.0,
               "predictor_mb": 1950.0, "l1": 0.2}
        sim = {"variant": "w8a4_fake", "simulated": True, "l1": 0.21}
        row = [line for line in table([ref, sim], ref).splitlines() if line.startswith("| w8a4_fake")][0]
        cells = [c.strip() for c in row.strip("|").split("|")]
        self.assertEqual(cells[1:5], ["simulated"] * 4)  # ms / step, peak memory, KV cache, predictor size
        self.assertEqual(cells[5:], ["0.21000", "+5.000%"])

    def test_bench_writes_the_row_and_does_not_load_the_model(self):
        from experiments import bench
        with mock.patch.object(kernels, "error", lambda quant, attn, device=None: "no such kernel" if attn == "sage" else None):
            self.assertEqual(bench.unavailable_row("fp16+sage", "fp16", True),
                             {"variant": "fp16+sage", "quant": "fp16", "attn": "sage", "unavailable": "no such kernel"})
            self.assertIsNone(bench.unavailable_row("fp16", "fp16", False))


if __name__ == "__main__":
    unittest.main()
