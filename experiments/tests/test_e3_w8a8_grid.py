# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""The W8A8 variants on the int8 kernel, by where their outlier fix is applied. "Offline": folded into weights once.
"Online": a floating-point step at run time where nothing can be folded (the input of the MLP's down projection,
after the GELU; for QuaRot also the head mix in front of attn.proj).

  A  w8a8_fused                   no fix
  B  w8a8_smooth                  SmoothQuant offline (q, kv, fc1 through the norms; attn.proj through the V rows)
  C  w8a8_smoothon                SmoothQuant online only (a per-channel scale at mlp.fc2's input)
  D  w8a8_smoothboth              B and C
  E  quarot_w8a8_fused_offline    QuaRot offline only (residual stream, values)
  F  quarot_w8a8_fused_online     QuaRot online only (Hadamards at mlp.fc2's and attn.proj's input)
  G  quarot_w8a8_fused            QuaRot offline and online

Without rounding every one of them computes the released model's function."""
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn

from experiments import kernels, quant, quarot, smoothquant
from experiments.tests.test_e3_quarot import cached, full, inputs, tiny_predictor

GRID = ("w8a8_fused", "w8a8_smooth", "w8a8_smoothon", "w8a8_smoothboth", "quarot_w8a8_fused_offline",
        "quarot_w8a8_fused_online", "quarot_w8a8_fused")


def eager(x, w, s, b, dtype, in_scale=None):
    """The compiled graph, uncompiled and without the half-precision output a GPU caller asks for (CPU tests)."""
    return quant._w8a8_linear(x, w, s, b, x.dtype, in_scale)


def outlier_predictor(seed=0):
    """The toy predictor with a few loud channels where each fix acts: the residual stream and the GELU's output."""
    model = tiny_predictor(seed)
    with torch.no_grad():
        for block in model.predictor_blocks:
            block.norm1.weight[[3, 17]] *= 30
            block.mlp.fc1.weight[[5, 40]] *= 25  # two loud channels at mlp.fc2's input
            block.mlp.fc1.bias[[5, 40]] += 3
    return model


class GridTest(unittest.TestCase):
    def tearDown(self):
        quarot.remove()
        kernels.reset()

    def calibration(self, model, x):
        stats = smoothquant.collect_act_stats(model, lambda: cached(model, *x))
        f = tempfile.NamedTemporaryFile(suffix=".pt")
        torch.save(stats, f.name)
        self.addCleanup(f.close)
        return stats, f.name

    def test_online_smoothing_scales_the_down_projections_input_at_run_time(self):
        x = inputs()
        model = outlier_predictor()
        ref = cached(model, *x)
        stats, _ = self.calibration(model, x)
        applied = smoothquant.smooth_online(model, stats, 0.5)
        self.assertEqual(sorted(applied), ["predictor_blocks.0.mlp.fc2", "predictor_blocks.1.mlp.fc2"])
        fc2 = model.predictor_blocks[0].mlp.fc2
        self.assertIsInstance(fc2, smoothquant.ScaledLinear)
        s = applied["predictor_blocks.0.mlp.fc2"]
        self.assertGreater(float(s.max() / s.median()), 3)  # the loud channels are scaled down the most
        self.assertTrue(torch.allclose(fc2.input_scale.float() * s, torch.ones_like(s), atol=1e-6))
        self.assertLess(float((cached(model, *x) - ref).abs().max() / ref.abs().max()), 1e-9)
        self.assertLess(float((full(model, *x) - full(outlier_predictor(), *x)).abs().max()), 1e-9)

    def test_without_rounding_every_variant_computes_the_released_function(self):
        x = inputs()
        steps = {  # variant -> (SmoothQuant offline, SmoothQuant online, QuaRot offline, QuaRot online)
            "w8a8_fused": (0, 0, 0, 0), "w8a8_smooth": (1, 0, 0, 0), "w8a8_smoothon": (0, 1, 0, 0),
            "w8a8_smoothboth": (1, 1, 0, 0), "quarot_w8a8_fused_offline": (0, 0, 1, 0),
            "quarot_w8a8_fused_online": (0, 0, 0, 1), "quarot_w8a8_fused": (0, 0, 1, 1),
            "quarot_w8a8_smoothboth_fused_offline": (1, 1, 1, 0), "quarot_w8a8_smoothboth_fused": (1, 1, 1, 1)}
        self.assertEqual(set(GRID) - set(steps), set())
        for variant, (sq_off, sq_on, qr_off, qr_on) in steps.items():
            quarot.remove()
            model = outlier_predictor()
            ref = cached(model, *x)
            stats, _ = self.calibration(model, x)
            self.assertEqual(quant.variant_steps(variant), dict(smooth_offline=bool(sq_off), smooth_online=bool(sq_on),
                                                                rotate_offline=bool(qr_off), rotate_online=bool(qr_on)))
            if sq_off or sq_on:
                smoothquant.apply_smoothing(model, stats, 0.5, offline=bool(sq_off), online=bool(sq_on))
            if qr_off or qr_on:
                quarot.rotate(model, seed=0, offline=bool(qr_off), online=bool(qr_on))
            self.assertLess(float((cached(model, *x) - ref).abs().max() / ref.abs().max()), 1e-9, variant)

    def test_every_variant_runs_on_the_int8_kernel(self):
        """Each grid variant is registered, is not a simulation, and puts every quantized linear on the kernel."""
        from experiments.bench import parse_variant
        from experiments.runner import INT8_MODES, QUANT_MODES
        x = inputs()
        for variant in GRID:
            quarot.remove()
            self.assertIn(variant, QUANT_MODES)
            self.assertIn(variant, INT8_MODES)
            self.assertFalse(kernels.simulated(variant), variant)
            self.assertIn("torch._int_mm", kernels.quant_kernel(variant))
            self.assertEqual(parse_variant(variant + "+sage", QUANT_MODES), (variant, True))
            model = outlier_predictor()
            ref = cached(model, *x)
            _, calib = self.calibration(model, x)
            with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
                info = quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=calib)
                out = cached(model, *x)
            self.assertEqual(info["quantized_linears"], 2 * 5 + 2, variant)
            kinds = {type(m) for m in model.modules() if isinstance(m, (nn.Linear, quant.FakeQuantLinear))
                     and m.in_features % 8 == 0 and m.out_features % 8 == 0 and "encoder" not in type(m).__name__}
            fused = [m for m in model.predictor_blocks.modules() if isinstance(m, quant.W8A8FusedLinear)]
            self.assertEqual(len(fused), 2 * 5, variant)
            self.assertFalse(any(isinstance(m, (nn.Linear, quant.FakeQuantLinear))
                                 for m in model.predictor_blocks.modules()), (variant, kinds))
            self.assertLess(float((out - ref).abs().mean() / ref.abs().mean()), 0.5, variant)
            self.assertGreater(float((out - ref).abs().mean()), 0, variant)

    def test_online_smoothing_is_one_multiply_inside_the_quantizers_graph(self):
        """The run-time scale is an argument of the compiled quantize -> int8 GEMM -> rescale function: no separate
        module call in front of it. Numerically it is the simulated layer on the scaled input."""
        torch.manual_seed(0)
        lin = nn.Linear(64, 32)
        x = torch.randn(40, 64)
        x[:, [3, 9]] *= 40
        s = smoothquant._scales(x.abs().amax(0), lin.weight.detach().abs().amax(0), 0.5)
        scaled = smoothquant.ScaledLinear.from_linear(lin, s)
        self.assertTrue(torch.allclose(scaled(x), lin(x), atol=1e-4))
        layer, sim = quant.W8A8FusedLinear(scaled), quant.FakeQuantLinear(scaled, 8, 8)
        self.assertEqual(tuple(layer.input_scale.shape), (1, 64))
        seen = []

        def spy(x2, w, sc, b, dtype, in_scale=None):
            seen.append((x2, in_scale))
            return eager(x2, w, sc, b, dtype, in_scale)
        with mock.patch.object(quant, "_w8a8_linear_compiled", spy):
            y = layer(x)
        self.assertTrue(torch.equal(seen[0][0], x))  # the layer hands over the unscaled input ...
        self.assertIs(seen[0][1], layer.input_scale)  # ... and its scale
        self.assertTrue(torch.allclose(y, sim(x), atol=1e-4))
        plain_error = float((quant.FakeQuantLinear(lin, 8, 8)(x) - lin(x)).abs().mean())
        self.assertLess(float((y - lin(x)).abs().mean()), plain_error)  # the loud channels no longer set the step
        with self.assertRaises(NotImplementedError):  # a kernel that would drop the scale silently
            quant.W8A8Linear(scaled)

    def test_the_rotation_hook_wraps_sageattention_and_mixes_its_output(self):
        """`+sage`: SageAttention's wrapper is installed first and the rotation's hook wraps it, so the head mix acts
        on the SageAttention kernel's output. (The kernel itself is replaced here by an exact stand-in: it does not
        build on this cluster. With it exact, the model's output must not change.)"""
        import sys
        import types
        from experiments import sage_attn

        def stand_in(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None):
            g = q.shape[1] // k.shape[1]
            return torch.nn.functional.scaled_dot_product_attention(q, k.repeat_interleave(g, 1),
                                                                    v.repeat_interleave(g, 1), scale=sm_scale)
        x = inputs()
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            for variant in ("quarot_w8a8_fused", "quarot_w8a8_fused_online"):
                quarot.remove()
                model = outlier_predictor()
                quant.apply_variant(model, variant)
                ref = cached(model, *x)
                quarot.remove()
                with mock.patch.dict(sys.modules, {"sageattention": types.SimpleNamespace(sageattn=stand_in)}), \
                        mock.patch.object(kernels, "_sage_probe", lambda device: None), \
                        mock.patch.object(sage_attn, "HEAD_DIMS", (24,)):
                    sage_attn.apply(device="cpu")
                    try:
                        model = outlier_predictor()
                        quant.apply_variant(model, variant)
                        out = cached(model, *x)
                        served = dict(sage_attn.STATS)
                    finally:
                        quarot.remove()
                        sage_attn.remove()
                self.assertGreater(served["sage"], 0, served)
                self.assertLess(float((out - ref).abs().max() / ref.abs().max()), 1e-6, variant)

    def test_a_kernel_installed_after_the_rotation_does_not_drop_the_head_mix(self):
        """The head mix lives in the attention hook. If something replaces modules.attention after the model was
        rotated (SageAttention applied late), the next forward of a rotated attention module puts the hook back
        around it: the output stays right and the new kernel is the one that runs."""
        from app.robo_jepa.robo_jepa.models.utils import modules
        x = inputs()
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            model = outlier_predictor()
            quant.apply_variant(model, "quarot_w8a8_fused")
            ref = cached(model, *x)
            stock, calls = quarot._hook["stock"], []

            def late(*args, **kwargs):
                calls.append(1)
                return stock(*args, **kwargs)
            try:
                modules.attention = late
                out = cached(model, *x)
            finally:
                quarot.remove()
                modules.attention = stock
        self.assertTrue(calls)
        self.assertTrue(torch.equal(out, ref))

    def test_the_fallback_transform_runs_inside_one_compiled_graph_with_the_activation_and_the_linear(self):
        """Without the CUDA kernel the transform is tensor operations, and those are faster inside the compiled
        region: activation * signs -> Hadamard -> quantize -> int8 GEMM -> rescale is ONE compiled call per block,
        and the activation module passes its input through. Same output as the steps run one after the other."""
        x = inputs()
        with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
            for variant in ("quarot_w8a8_fused", "quarot_w8a8_smoothon_fused_online"):
                quarot.remove()
                model = outlier_predictor()
                with tempfile.NamedTemporaryFile(suffix=".pt") as f:
                    torch.save(smoothquant.collect_act_stats(model, lambda: cached(model, *x)), f.name)
                    info = quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=f.name)
                self.assertTrue(info["hadamard_in_compiled_graph"], variant)
                ref = cached(model, *x)  # on the CPU: the steps one after the other
                calls = []

                def one_graph(x2, vec, pt, hs, w, scale, bias, dtype, approximate):
                    calls.append((vec is not None, pt is not None, hs is not None))  # as `eager`: no fp16 output
                    return quarot._fc2_graph(x2, vec, pt, hs, w, scale, bias, x2.dtype, approximate)
                with mock.patch.object(quarot, "_use_compiled", lambda t: True), \
                        mock.patch.object(quarot, "_fc2_graph_compiled", one_graph), \
                        mock.patch.object(quarot, "_scaled_gelu_compiled",
                                          side_effect=AssertionError("a separate activation kernel")), \
                        mock.patch.object(quarot, "run_time_hadamard",
                                          side_effect=AssertionError("a separate transform")), \
                        mock.patch.object(quarot, "_head_mix_compiled", quarot._head_mix):
                    out = cached(model, *x)
                self.assertEqual(set(calls), {(True, True, True)}, variant)
                self.assertEqual(len(calls) % len(model.predictor_blocks), 0)
                self.assertLess(float((out - ref).abs().max() / ref.abs().max()), 1e-6, variant)

    def test_with_a_kernel_the_transform_stays_outside_the_compiled_graph(self):
        """fast_hadamard_transform is a C++ extension: it cannot be traced, so the model calls it between the
        compiled activation and the compiled linear."""
        x = inputs()
        stand_in = RunTimeHadamardTest.stand_in((1, 12))
        quarot._plans.clear()
        try:
            with mock.patch.object(quant, "_w8a8_linear_compiled", eager), \
                    mock.patch.object(quarot, "_kernel_fn", stand_in), \
                    mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
                model = outlier_predictor()
                info = quant.apply_variant(model, "quarot_w8a8_fused")
                ref = cached(model, *x)
                with mock.patch.object(quarot, "_use_compiled", lambda t: True), \
                        mock.patch.object(quarot, "_fc2_graph_compiled", side_effect=AssertionError("one graph")), \
                        mock.patch.object(quarot, "_scaled_gelu_compiled", quarot._scaled_gelu), \
                        mock.patch.object(quarot, "_head_mix_compiled", quarot._head_mix):
                    out = cached(model, *x)
        finally:
            quarot._plans.clear()
        self.assertEqual((info["hadamard_impl"], info["hadamard_in_compiled_graph"]), ("kernel", False))
        self.assertTrue(torch.equal(out, ref))

    def test_smoothing_variants_report_what_they_smooth(self):
        x = inputs()
        expected = {"w8a8_smooth": (9, None), "w8a8_smoothon": (0, 2), "w8a8_smoothboth": (9, 2)}
        for variant, (offline, online) in expected.items():
            model = outlier_predictor()
            _, calib = self.calibration(model, x)
            with mock.patch.object(quant, "_w8a8_linear_compiled", eager):
                info = quant.apply_variant(model, variant, smooth_alpha=0.5, calib_stats=calib)
            self.assertEqual((info["smoothed_linears"], info.get("smoothed_online_linears")), (offline, online), variant)
            self.assertEqual(model.predictor_blocks[0].mlp.fc2.input_scale is not None, online is not None, variant)


def package_kernel():
    try:
        import fast_hadamard_transform  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return torch.cuda.is_available()


class RunTimeHadamardTest(unittest.TestCase):
    """The transform in front of the MLP's down projection: bare (not normalised), in the caller's dtype, by
    fast_hadamard_transform's CUDA kernel where it is installed and by tensor operations elsewhere."""

    def tearDown(self):
        quarot.remove()
        quarot._plans.clear()

    def test_tensor_fallback_is_the_dense_product(self):
        g = torch.Generator().manual_seed(0)
        for n in (8, 24, 96, 384, 2048, 4096):  # 4096 = 1 * 4096 takes the butterfly path
            x = torch.randn(2, 3, n, generator=g, dtype=torch.float64)
            got = quarot.run_time_hadamard(x)
            self.assertTrue(torch.allclose(got, x @ quarot.hadamard(n), atol=1e-9), n)
            self.assertTrue(torch.allclose(got, quarot.hadamard_transform(x) * n ** 0.5, atol=1e-9), n)
            self.assertEqual(got.dtype, x.dtype)

    def test_without_the_package_the_plan_is_the_fallback_and_says_why(self):
        with mock.patch.dict("os.environ", {"RJ_HADAMARD": "tensor"}):
            self.assertEqual(quarot.hadamard_plan(384), ("tensor", None, "RJ_HADAMARD=tensor"))
        quarot._plans.clear()
        with mock.patch.object(quarot, "_kernel_fn", lambda m: None), \
                mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
            impl, matrix, why = quarot.hadamard_plan(384)
        self.assertEqual((impl, matrix), ("tensor", None))
        self.assertIn("not importable", why)
        quarot._plans.clear()
        with mock.patch.object(quarot, "_probe_device", lambda: None):
            self.assertEqual(quarot.hadamard_plan(384), ("tensor", None, "no CUDA device"))

    @staticmethod
    def stand_in(names=(1, 12)):
        """A CPU stand-in for the package: its power-of-two function multiplies by the Sylvester matrix (as the
        package documents), its 12N function by a Hadamard matrix that is NOT ours (columns permuted and negated)."""
        def kernel(m):
            if m not in names:
                return None
            if m == 1:
                return lambda x, scale=1.0: (x @ quarot.hadamard(x.shape[-1]).to(x.dtype)) * scale

            def foreign(x, scale=1.0):
                n = x.shape[-1]
                g = torch.Generator().manual_seed(n)
                r = quarot.hadamard(n)[:, torch.randperm(n, generator=g)] * (torch.randint(0, 2, (n,), generator=g) * 2 - 1)
                return (x @ r.to(x.dtype)) * scale
            return foreign
        return kernel

    def plan(self, n, names):
        quarot._plans.clear()
        with mock.patch.object(quarot, "_kernel_fn", self.stand_in(names)), \
                mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
            return quarot.hadamard_plan(n)

    def package(self, top=("hadamard_transform",),
                interface=("hadamard_transform", "hadamard_transform_12N", "hadamard_transform_20N")):
        """Stand-in modules laid out as fast_hadamard_transform 1.1.0 is: the package exports hadamard_transform
        only; the 12N / 20N functions live in its fast_hadamard_transform_interface module."""
        import sys
        import types
        kernel = self.stand_in((1, 12, 20))
        fns = {"hadamard_transform": kernel(1), "hadamard_transform_12N": kernel(12),
               "hadamard_transform_20N": kernel(20)}
        pkg = types.ModuleType("fast_hadamard_transform")
        sub = types.ModuleType("fast_hadamard_transform.fast_hadamard_transform_interface")
        for module, names in ((pkg, top), (sub, interface)):
            for name in names:
                setattr(module, name, fns[name])
        return mock.patch.dict(sys.modules, {pkg.__name__: pkg, sub.__name__: sub})

    def test_the_one_call_kernels_are_found_in_the_packages_interface_module(self):
        """Looking only at the top-level package (which 1.1.0 does not export them from) would never find the
        one-call kernel, and every row would drop to the power-of-two recipe without saying why."""
        import sys
        sub = "fast_hadamard_transform.fast_hadamard_transform_interface"
        with self.package(), mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
            for m, name in ((12, "hadamard_transform_12N"), (20, "hadamard_transform_20N")):
                self.assertIs(quarot._kernel_fn(m), getattr(sys.modules[sub], name))
            self.assertIs(quarot._kernel_fn(1), sys.modules["fast_hadamard_transform"].hadamard_transform)
            quarot._plans.clear()
            impl, _, note = quarot.hadamard_plan(384)
            self.assertEqual((impl, note), ("kernel", f"{sub}.hadamard_transform_12N"))  # where it was found
        with self.package(top=("hadamard_transform", "hadamard_transform_12N")), \
                mock.patch.object(quarot, "_probe_device", lambda: "cpu"):  # a version that exports it: found there
            quarot._plans.clear()
            self.assertEqual(quarot.hadamard_plan(384)[::2], ("kernel", "fast_hadamard_transform.hadamard_transform_12N"))

    def test_a_package_without_the_one_call_kernel_says_so_in_the_plan(self):
        with self.package(interface=("hadamard_transform",)), \
                mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
            self.assertIsNone(quarot._kernel_fn(12))
            quarot._plans.clear()
            impl, matrix, note = quarot.hadamard_plan(384)
        self.assertEqual((impl, matrix), ("kernel_pow2", None))
        self.assertIn("no hadamard_transform_12N in fast_hadamard_transform or "
                      "fast_hadamard_transform.fast_hadamard_transform_interface", note)

    def test_the_plan_prefers_one_kernel_call_then_the_power_of_two_kernel_then_tensor_operations(self):
        impl, matrix, note = self.plan(384, (1, 12))
        self.assertEqual((impl, tuple(matrix.shape)), ("kernel", (384, 384)), note)
        self.assertFalse(torch.equal(matrix, quarot.hadamard(384)))  # read off the kernel, not assumed
        self.assertTrue(torch.equal(matrix @ matrix.T, 384 * torch.eye(384, dtype=matrix.dtype)))
        impl, matrix, note = self.plan(384, (1,))  # no 12N function: QuaRot's own recipe (matmul_hadU_cuda)
        self.assertEqual((impl, matrix), ("kernel_pow2", None), note)
        self.assertEqual(self.plan(384, ())[:2], ("tensor", None))
        with mock.patch.dict("os.environ", {"RJ_HADAMARD": "pow2"}):
            self.assertEqual(self.plan(384, (1, 12))[:2], ("kernel_pow2", None))
        self.assertEqual(self.plan(512, (1, 12))[0], "kernel_pow2")  # a power of two: the same matrix as ours

    def test_the_power_of_two_kernel_with_our_paley_factor_agrees_with_the_tensor_fallback(self):
        x = torch.randn(2, 5, 384, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        for key in quarot.HADAMARD_STATS:
            quarot.HADAMARD_STATS[key] = 0
        with mock.patch.object(quarot, "_kernel_fn", self.stand_in((1,))):
            got = quarot.run_time_hadamard(x, "kernel_pow2")
        self.assertEqual(quarot.HADAMARD_STATS, {"kernel": 0, "kernel_pow2": 1, "tensor": 0})
        self.assertIn("power-of-two part", quarot.hadamard_used())
        self.assertTrue(torch.allclose(got, quarot.run_time_hadamard(x, "tensor"), atol=1e-9))
        self.assertTrue(torch.allclose(got, x @ quarot.hadamard(384), atol=1e-9))

    def test_on_the_int8_kernel_the_paley_product_after_the_kernel_is_compiled(self):
        """QuaRot's recipe leaves one small batched product after the kernel call; on the int8-kernel variants it
        is a max-autotune graph, so the fastest of the library call and Inductor's templates is the one that runs."""
        x = torch.randn(2, 5, 384, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
        seen = []

        def spy(pt, y):
            seen.append(tuple(y.shape))
            return quarot._paley_product(pt, y)
        with mock.patch.object(quarot, "_kernel_fn", self.stand_in((1,))), \
                mock.patch.object(quarot, "_paley_product_compiled", spy):
            plain = quarot.run_time_hadamard(x, "kernel_pow2")
            self.assertEqual(seen, [])
            got = quarot.run_time_hadamard(x, "kernel_pow2", compiled=True)
        self.assertEqual(seen, [(10, 12, 32)])
        self.assertTrue(torch.equal(got, plain))

    def test_weights_folded_for_each_plan_compute_the_released_function(self):
        x = inputs()
        for names, expect in (((1, 12), "kernel"), ((1,), "kernel_pow2"), ((), "tensor")):
            quarot.remove()
            quarot._plans.clear()
            model = outlier_predictor()
            ref = cached(model, *x)
            with mock.patch.object(quarot, "_kernel_fn", self.stand_in(names)), \
                    mock.patch.object(quarot, "_probe_device", lambda: "cpu"):
                info = quarot.rotate(model, seed=0, kernel=True)
                out = cached(model, *x)
            self.assertEqual(info["hadamard_impl"], expect, info["hadamard_impl_note"])
            self.assertLess(float((out - ref).abs().max()), 1e-9, expect)

    def test_a_model_folded_for_the_kernel_refuses_any_other_transform(self):
        mix = quarot.MixThenLinear(nn.Linear(96, 8), None, impl="kernel")
        with mock.patch.object(quarot, "_kernel_fn", lambda m: None), self.assertRaises(kernels.KernelUnavailable):
            mix(torch.randn(2, 96))

    def test_the_calls_of_each_implementation_are_counted_for_the_result_record(self):
        for key in quarot.HADAMARD_STATS:
            quarot.HADAMARD_STATS[key] = 0
        self.assertEqual(quarot.hadamard_used(), "none ran")
        quarot.run_time_hadamard(torch.randn(2, 96))
        self.assertEqual((quarot.HADAMARD_STATS, quarot.hadamard_used()),
                         ({"kernel": 0, "kernel_pow2": 0, "tensor": 1}, "tensor operations (fallback)"))

    @unittest.skipUnless(package_kernel(), "fast_hadamard_transform is not installed here (it needs CUDA)")
    def test_the_package_kernel_agrees_with_the_tensor_fallback(self):
        """The check asked for: where the package exists, its kernel and the tensor fallback compute the same
        transform (QuaRot's recipe: the kernel on the power-of-two part, our Paley factor on the rest)."""
        for n in (512, 384, 6144):
            for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 1e-2)):
                x = torch.randn(4, 7, n, device="cuda", dtype=dtype)
                got = quarot.run_time_hadamard(x, "kernel_pow2")
                ref = quarot.run_time_hadamard(x.double(), "tensor")
                self.assertEqual((got.dtype, got.shape), (dtype, x.shape))
                self.assertLess(float((got.double() - ref).abs().max() / ref.abs().max()), tol, (n, dtype))

    @unittest.skipUnless(package_kernel(), "fast_hadamard_transform is not installed here (it needs CUDA)")
    def test_the_one_call_kernel_multiplies_by_the_matrix_the_weights_are_folded_with(self):
        for n in (384, 6144):
            impl, r, note = quarot.hadamard_plan(n)
            self.assertEqual(impl, "kernel", note)
            self.assertTrue(torch.equal(r @ r.T, n * torch.eye(n, dtype=r.dtype)))
            for dtype in (torch.float16, torch.float32):
                x = torch.randn(4, 7, n, device="cuda", dtype=dtype)
                ref = x.double() @ r.cuda()
                got = quarot.run_time_hadamard(x, "kernel")
                self.assertEqual((got.dtype, got.shape), (dtype, x.shape))
                self.assertLess(float((got.double() - ref).abs().max() / ref.abs().max()), 1e-2, (n, dtype))
            same_matrix = torch.equal(r, quarot.hadamard(n))  # informative: is it our own construction?
            print(f"fast_hadamard_transform size {n}: {note}; the same matrix as hadamard(n): {same_matrix}")

    @unittest.skipUnless(package_kernel(), "fast_hadamard_transform is not installed here (it needs CUDA)")
    def test_a_model_folded_for_the_kernel_computes_the_released_function(self):
        x = [t.cuda().float() if t.is_floating_point() else t.cuda() for t in inputs()]
        for offline in (True, False):
            model = outlier_predictor().float().cuda()
            ref = cached(model, *x)
            info = quarot.rotate(model, seed=0, offline=offline, online=True, kernel=True)
            self.assertIn(info["hadamard_impl"], ("kernel", "kernel_pow2"), info["hadamard_impl_note"])
            self.assertLess(float((cached(model, *x) - ref).abs().max() / ref.abs().max()), 2e-4)
            quarot.remove()


if __name__ == "__main__":
    unittest.main()
