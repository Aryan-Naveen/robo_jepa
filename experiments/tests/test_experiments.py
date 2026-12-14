# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import numpy as np
from experiments.runner import commands, elites, ladder, parser, task_spec, write_json
from experiments.metrics import module_metrics, summarize, trial_metrics


def configs(*args):
    return ladder(parser().parse_args(["run", "--preset", "legacy", "--output", "/tmp/test-experiment", *args]))


def config(*args):
    return configs(*args)[0]


def call(decision=1):
    return dict(module="predictor", decision=decision, batch_size=2, output_tokens=600, latency_s=0.2,
                flops=800, allocated_before_bytes=100, allocated_after_bytes=200,
                peak_allocated_bytes=300, peak_increment_bytes=200)


class ExperimentsTest(unittest.TestCase):
    def test_deferred_cameras_preserve_default_config_and_planner_command(self):
        default = config()
        deferred = config("--defer-camera-rendering")
        self.assertNotIn("defer_camera_rendering", default)
        self.assertTrue(deferred.pop("defer_camera_rendering"))
        self.assertEqual(default, deferred)
        server, planner = commands(default, Path("/tmp/trial"))
        fast_server, fast_planner = commands(config("--defer-camera-rendering"), Path("/tmp/trial"))
        self.assertEqual(planner, fast_planner)
        self.assertIn("--defer-camera-rendering", fast_server)
        fast_server.remove("--defer-camera-rendering")
        self.assertEqual(server, fast_server)

    def test_obstacle_adjustments_and_budget(self):
        c = config()
        self.assertEqual((c["planning_steps"], c["horizon"], c["embodiment_id"]), (18, 5, 3))
        server, planner = commands(c, Path("/tmp/trial"))
        for flag, value in [("--reach_min_distance", "0.25"), ("--reach_max_distance", "0.5"), ("--obstacle_clearance_m", "0.03")]:
            self.assertEqual(server[server.index(flag) + 1], value)
        self.assertEqual(planner[planner.index("--num_batches") + 1], "64")

    def test_all_tasks(self):
        for task in ("reach", "object_reach", "obstacle_reach", "push"):
            c = config("--task", task)
            server, planner = commands(c, Path("/tmp/trial"))
            self.assertIn("franka_omron_state_delta", server)
            self.assertEqual(planner[planner.index("--embodiment_id") + 1], "3")
            spec = task_spec(c, 17)
            self.assertEqual(spec["goal"]["mode"], "goal")
            self.assertIn(17, spec["init"].values())

    def test_invalid_settings(self):
        for args in [("--samples", "1"), ("--samples", "17"), ("--port", "29531"), ("--seed", "-1"), ("--reach-min-distance", "0.8")]:
            with self.assertRaises(ValueError):
                config(*args)

    def test_module_aggregation(self):
        m = module_metrics([call(), call()])
        self.assertEqual(m["tokens_per_second"], 3000)
        self.assertEqual(m["latency_amortized_sample_s"], 0.1)
        self.assertEqual(m["flops"], 1600)
        self.assertEqual(m["macs"], 800)
        self.assertEqual(m["average_boundary_allocated_bytes"], 150)
        self.assertEqual(m["peak_allocated_bytes"], 300)
        c = call()
        c["flops"] = None
        self.assertIsNone(module_metrics([c])["flops"])
        self.assertIsNone(module_metrics([]))

    def test_success_steps_and_failed_trial_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            # push: success is the simulator's flag at any step
            c = config("--task", "push", "--trials", "3")
            write_json(out / "config.json", c)
            for seed, success in [(0, [False, True, False]), (1, [False] * 3)]:
                trial = out / f"trial_{seed:05d}"
                trial.mkdir()
                np.savez(trial / "episode_task_0.npz", env_rewards=[0.2, 0.8, 0.5], env_info_success=success)
                write_json(trial / "efficiency.json", {"calls": [call(i) for i in range(1, 4)],
                    "decisions": [dict(index=i, latency_s=0.3) for i in range(1, 4)]})
                m = trial_metrics(trial, c)
                self.assertEqual(m["planning_steps_to_success"], 2 if seed == 0 else None)
                self.assertEqual(m["task_progress"], 0.5)
                write_json(trial / "metrics.json", m)
            failed = out / "trial_00002"
            failed.mkdir()
            write_json(failed / "failure.json", {"error": "OOM"})
            s = summarize(out)
            self.assertEqual(s["success_rate"], 0.5)
            self.assertEqual(s["mean_planning_steps_to_success"], 2)
            self.assertEqual(s["failed_seeds"], [2])
            self.assertTrue((out / "trials.csv").exists())

    def test_reach_success_is_final_distance(self):
        with tempfile.TemporaryDirectory() as td:
            trial = Path(td) / "trial_00000"
            trial.mkdir()
            c = config("--success-distance", "0.05", "--success-reference", "target")
            # the host task's flag is always False; a dip below 5 cm that ends at 7 cm is not a success
            np.savez(trial / "episode_task_0.npz", env_rewards=[0.2, 0.9, 0.8], env_info_success=[False] * 3,
                     env_info_reach_distance_to_goal=[0.3, 0.04, 0.07], env_info_reach_d0=[0.4] * 3)
            write_json(trial / "efficiency.json", {"calls": [], "decisions": [dict(index=i, latency_s=0.3) for i in (1, 2, 3)]})
            m = trial_metrics(trial, c)
            self.assertFalse(m["success"])
            self.assertTrue(m["success_any_step"])
            self.assertEqual((m["final_distance_m"], m["start_distance_m"], m["planning_steps_to_success"]), (0.07, 0.4, 2))
            # goal_pose reference: distance to the pose where the goal image was taken (poses[0])
            poses = np.zeros((5, 7))
            poses[0, :3] = [1, 0, 0]
            poses[1:, 0] = [0.5, 0.9, 0.95, 0.97]
            np.savez(trial / "episode_task_0.npz", env_rewards=[0.2, 0.9, 0.8], env_info_success=[False] * 3,
                     env_info_reach_distance_to_goal=[0.3, 0.04, 0.07], env_info_reach_d0=[0.4] * 3, poses=poses)
            m = trial_metrics(trial, config())
            self.assertEqual(m["distance_reference"], "goal_pose")
            self.assertAlmostEqual(m["final_distance_m"], 0.03)
            self.assertAlmostEqual(m["start_distance_m"], 0.5)
            self.assertTrue(m["success"])
            self.assertEqual(m["final_distance_target_m"], 0.07)

    def test_ladder_and_elites(self):
        cs = configs("--preset", "smoke")
        self.assertEqual([c["samples"] for c in cs], [16, 64, 256])
        self.assertEqual({(c["trials"], c["planning_steps"], c["cem_iterations"]) for c in cs}, {(1, 6, 3)})
        self.assertTrue(cs[0]["output"].endswith("n0016"))
        # explicit options beat the preset
        self.assertEqual(config("--preset", "smoke", "--samples", "32", "--trials", "2")["trials"], 2)
        self.assertEqual([elites(n, 0.02, 4) for n in (4, 16, 64, 256, 512, 1024)], [2, 4, 4, 5, 10, 20])
        server, planner = commands(config("--samples", "1024"), Path("/tmp/trial"))
        self.assertEqual(planner[planner.index("--cutoff") + 1], "20")
        self.assertEqual(config("--samples", "8")["batch_size"], 8)

    def test_quant_variant_config(self):
        self.assertEqual((config()["quant"], config()["flops"]), ("none", "once"))
        c = config("--quant", "w8a8_fused")
        self.assertEqual((c["quant"], c["flops"]), ("w8a8_fused", "off"))  # counting would disable torch.compile
        self.assertEqual(config("--quant", "fp16")["flops"], "once")
        with self.assertRaises(SystemExit):
            config("--quant", "int4")

    def test_int8_linear_matches_float(self):
        import torch
        from experiments.quant import model_size_bytes, quantize_model
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 32),
                                    torch.nn.GELU(), torch.nn.Linear(32, 36))  # 36 outputs: not a multiple of 8
        x = torch.randn(5, 64)
        reference = model(x)
        fp_bytes = model_size_bytes(model)
        self.assertEqual(quantize_model(model, "w8a8_fake"), ["0", "2"])
        self.assertIsInstance(model[4], torch.nn.Linear)  # left in float
        rel = (model(x) - reference).abs().max() / reference.abs().max()
        self.assertLess(float(rel), 0.03)
        self.assertLess(model_size_bytes(model), fp_bytes)
        self.assertEqual(quantize_model(model, "none"), [])

    def test_smooth_variant_config(self):
        c = config("--quant", "w8a8_smooth", "--model-size", "100m")
        self.assertEqual((c["quant"], c["flops"], c["smooth_alpha"]), ("w8a8_smooth", "off", 0.7))
        self.assertTrue(c["calib_stats"].endswith("experiments/calib/droid_100m.pt"))
        self.assertNotIn("smooth_alpha", config("--quant", "w8a8_fused"))  # older configs still --resume
        with self.assertRaises(ValueError):
            config("--quant", "w8a8_smooth", "--model-size", "22m")  # no calibration stats shipped
        with self.assertRaises(ValueError):
            config("--quant", "w8a8_smooth", "--smooth-alpha", "1.5")

    def test_sage_attention_option(self):
        self.assertEqual(config("--attn", "sage")["attn"], "sage")
        self.assertNotIn("attn", config())  # older configs still --resume

    def test_cascade_option(self):
        c = config("--samples", "64", "--cascade-draft", "100m", "--rescore", "16")
        self.assertEqual((c["cascade_draft"], c["rescore"], c["cascade_draft_weights"]),
                         ("100m", 16, "cooldown_100m_150k.pth.tar"))
        self.assertNotIn("cascade_draft", config())  # older configs still --resume
        self.assertNotIn("cascade_draft_quant", c)  # fp target: fp draft
        q = config("--samples", "64", "--cascade-draft", "100m", "--quant", "w8a8_smooth")
        self.assertEqual(q["cascade_draft_quant"], "w8a8_smooth")  # the draft gets the target's variant
        self.assertTrue(q["cascade_draft_calib_stats"].endswith("droid_100m.pt"))
        with self.assertRaises(ValueError):
            config("--samples", "16", "--cascade-draft", "100m", "--rescore", "16")
        with self.assertRaises(ValueError):
            config("--samples", "64", "--cascade-draft", "100m", "--rescore-late", "32")

    def test_sage_attention_matches_sdpa(self):
        import importlib.util
        import torch
        if not torch.cuda.is_available() or importlib.util.find_spec("sageattention") is None:
            self.skipTest("needs CUDA and sageattention")
        from app.robo_jepa.robo_jepa.models.utils import modules
        from experiments import sage_attn
        orig = modules.attention
        try:
            sage_attn.apply()
            g = torch.Generator(device="cuda").manual_seed(0)
            q = torch.randn(2, 12, 300, 128, device="cuda", dtype=torch.float16, generator=g)
            k = torch.randn(2, 4, 600, 128, device="cuda", dtype=torch.float16, generator=g)  # GQA
            v = torch.randn(2, 4, 600, 128, device="cuda", dtype=torch.float16, generator=g)
            before = dict(sage_attn.STATS)
            out = modules.attention(q, k, v, None, attn_impl="sdpa")
            ref = orig(q, k, v, None, attn_impl="sdpa")
            self.assertEqual(sage_attn.STATS["sage"], before["sage"] + 1)
            self.assertLess(float((out - ref).norm() / ref.norm()), 0.05)
            modules.attention(q, k[:, :, :300], v[:, :, :300], None, is_causal=True, attn_impl="sdpa")  # stock path
            self.assertEqual(sage_attn.STATS["fallback"], before["fallback"] + 1)
        finally:
            modules.attention = orig

    def test_smoothquant_preserves_function_and_reduces_int8_error(self):
        import torch
        from torch import nn
        from experiments.quant import quantize_model
        from experiments.smoothquant import collect_act_stats, smooth_model

        class Attn(nn.Module):
            def __init__(self, dim, hq, hk):
                super().__init__()
                self.num_heads, self.num_kv_heads, self.head_dim = hq, hk, dim // hq
                if hq == hk:
                    self.qkv = nn.Linear(dim, 3 * dim)
                else:
                    self.q, self.kv = nn.Linear(dim, dim), nn.Linear(dim, 2 * hk * self.head_dim)
                self.proj = nn.Linear(dim, dim)

            def forward(self, x):  # same row layouts as RoPEAttention: (3, heads, hd) / (2, kv_heads, hd)
                hd = self.head_dim
                if hasattr(self, "qkv"):
                    q, k, v = self.qkv(x).unflatten(-1, (3, self.num_heads, hd)).permute(2, 0, 3, 1, 4)
                else:
                    q = self.q(x).unflatten(-1, (self.num_heads, hd)).transpose(1, 2)
                    k, v = self.kv(x).unflatten(-1, (2, self.num_kv_heads, hd)).permute(2, 0, 3, 1, 4)
                    g = self.num_heads // self.num_kv_heads
                    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                return self.proj(y.transpose(1, 2).flatten(2))

        class Block(nn.Module):
            def __init__(self, dim, hq, hk):
                super().__init__()
                self.norm1, self.attn, self.norm2 = nn.RMSNorm(dim), Attn(dim, hq, hk), nn.RMSNorm(dim)
                self.mlp = nn.Sequential()
                self.mlp.fc1, self.mlp.act, self.mlp.fc2 = nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)

            def forward(self, x):
                x = x + self.attn(self.norm1(x))
                return x + self.mlp(self.norm2(x))

        class Predictor(nn.Module):
            def __init__(self, hq, hk, dim=64):
                super().__init__()
                self.predictor_blocks = nn.ModuleList([Block(dim, hq, hk) for _ in range(2)])
                self.predictor_norm, self.predictor_proj = nn.RMSNorm(dim), nn.Linear(dim, 32)

            def forward(self, x):
                for b in self.predictor_blocks:
                    x = b(x)
                return self.predictor_proj(self.predictor_norm(x))

        for hq, hk in ((4, 4), (4, 2)):
            torch.manual_seed(0)
            model = Predictor(hq, hk).eval()
            with torch.no_grad():  # LLM-style outlier channels in the residual stream
                for b in model.predictor_blocks:
                    b.norm1.weight[[3, 17]] = 40.0
                    b.norm2.weight[[5]] = 30.0
            x = torch.randn(2, 24, 64)
            reference = model(x)
            plain = Predictor(hq, hk).eval()
            plain.load_state_dict(model.state_dict())
            quantize_model(plain, "w8a8_fake")
            plain_err = (plain(x) - reference).abs().mean()
            stats = collect_act_stats(model, lambda: model(x))
            smoothed = smooth_model(model, stats, 0.5)
            self.assertEqual(len(smoothed), 2 * 3 + 1 + (hq != hk) * 2)  # qkv|q+kv, proj, fc1 per block; head
            torch.testing.assert_close(model(x), reference, rtol=1e-4, atol=1e-4)
            quantize_model(model, "w8a8_fake")
            self.assertLess(float((model(x) - reference).abs().mean()), float(plain_err))

    def test_flops_counted_once_per_shape(self):
        import torch
        from experiments.instrument import Recorder
        layer = torch.nn.Linear(10, 20, bias=False)
        r = Recorder("once")
        f = r.wrap(layer, "encoder")
        for _ in range(3):
            f(torch.ones(2, 10))
        self.assertEqual([c["flops_counted"] for c in r.calls], [True, False, False])
        self.assertEqual([c["flops"] for c in r.calls], [800] * 3)
        m = module_metrics(r.calls)
        self.assertEqual((m["timed_calls"], m["flops"]), (2, 2400))

    def test_attention_flops_allow_grouped_query_heads(self):
        import torch
        from torch.utils.flop_counter import sdpa_flop_count
        from experiments.instrument import Recorder, sdpa_flops
        q, kv = (2, 8, 5, 16), (2, 8, 7, 16)
        self.assertEqual(sdpa_flops(q, kv, kv), sdpa_flop_count(q, kv, kv))  # same as torch for equal heads
        self.assertEqual(sdpa_flops(q, (2, 2, 7, 16), (2, 2, 7, 16)), sdpa_flop_count(q, kv, kv))  # GQA: 4 groups
        if torch.cuda.is_available():  # the fused kernels the predictor uses; torch's own formula asserts here
            dev = torch.device("cuda")
            attn = lambda x, k: torch.nn.functional.scaled_dot_product_attention(x, k, k, enable_gqa=True)
            k = torch.randn(1, 2, 64, 64, device=dev, dtype=torch.bfloat16)
            r = Recorder()
            r.wrap(attn, "predictor")(torch.randn(1, 8, 64, 64, device=dev, dtype=torch.bfloat16), k)
            self.assertEqual(r.calls[0]["flops"], sdpa_flops((1, 8, 64, 64), (1, 2, 64, 64), (1, 2, 64, 64)))

    def test_missing_success_is_not_failure(self):
        with tempfile.TemporaryDirectory() as td:
            trial = Path(td) / "trial_00000"
            trial.mkdir()
            np.savez(trial / "episode_task_0.npz", env_rewards=[1.0])
            write_json(trial / "efficiency.json", {"calls": [], "decisions": []})
            with self.assertRaisesRegex(ValueError, "success flags"):
                trial_metrics(trial, config())

    def test_actual_flop_counter_and_output_preserved(self):
        import torch
        from experiments.instrument import Recorder
        layer = torch.nn.Linear(10, 20, bias=False)
        x = torch.ones(2, 10)
        r = Recorder()
        torch.testing.assert_close(r.wrap(layer, "encoder")(x), layer(x))
        self.assertEqual(r.calls[0]["flops"], 800)
        self.assertEqual(r.calls[0]["output_tokens"], 2)
        self.assertIsNone(r.calls[0]["peak_allocated_bytes"])

    def test_cascade_cem(self):
        import torch
        from experiments.cascade import cascade_scorer, cem, sample
        a = parser().parse_args(["cascade", "--cem-iters", "4"])
        plans = sample(torch.zeros(5, 7), torch.full((5, 7), 0.1), 64, np.random.default_rng(0), 0.1)
        self.assertEqual(tuple(plans.shape), (64, 5, 7))
        self.assertLessEqual(float(plans[..., :3].norm(dim=-1).max()), 0.1 + 1e-6)
        self.assertEqual(float(plans[..., 3:].abs().max()), 0.0)  # translation only
        goal = torch.tensor([0.02, -0.01, 0.03])
        target = lambda p: -(p[:, :, :3] - goal).norm(dim=-1).sum(1)  # noqa: E731
        noisy = lambda p: target(p) + 0.01 * torch.randn(len(p))  # noqa: E731
        ref = cem(lambda p: (target(p), None), a, seed=3)
        # the draft's top M = all candidates: the cascade is target-only CEM
        self.assertTrue(torch.equal(cem(cascade_scorer(noisy, target, 64), a, seed=3), ref))
        # a draft that ranks like the target: the cascade keeps the target's elites
        self.assertTrue(torch.equal(cem(cascade_scorer(lambda p: 2 * target(p), target, 8), a, seed=3), ref))
        self.assertLess(float((ref[:, :3] - goal).norm(dim=-1).mean()), 0.03)
    def test_benchmark_options(self):
        c = config("--obstacle-class", "Toaster", "--maxnorm", "0.1", "--init-std", "0.1", "--running-cost",
                   "--view-weights", "0.8", "0.2")
        self.assertEqual((c["obstacle_class"], c["maxnorm"], c["init_std"], c["running_cost"], c["view_weights"]),
                         ("Toaster", 0.1, 0.1, True, [0.8, 0.2]))
        server, planner = commands(c, Path("/tmp/trial"))
        self.assertEqual(server[server.index("--obstacle_classes") + 1], "Toaster")
        self.assertEqual(planner[planner.index("--maxnorm") + 1], "0.1")
        self.assertEqual(planner[planner.index("--robot_init_std") + 1], "0.1")
        self.assertEqual(planner[planner.index("--view_weights") + 1:][:2], ["0.8", "0.2"])
        default = config()
        for k in ("obstacle_class", "maxnorm", "init_std", "running_cost", "view_weights"):
            self.assertNotIn(k, default)  # older configs still --resume
        server, planner = commands(default, Path("/tmp/trial"))
        self.assertEqual(server[server.index("--obstacle_classes") + 1], "CoffeeMachine")
        self.assertEqual(planner[planner.index("--maxnorm") + 1], "0.3")
        self.assertEqual(planner[planner.index("--view_weights") + 1:][:2], ["0.5", "0.5"])
        for bad in (("--maxnorm", "0"), ("--init-std", "-0.1"), ("--view-weights", "0", "0")):
            with self.assertRaises(ValueError):
                config(*bad)

    def test_calibrate_options(self):
        a = parser().parse_args(["calibrate", "--model-size", "300m"])
        self.assertEqual((a.n_clips, a.clip_seed, a.batch_size, a.out, a.force), (64, 7, 16, None, False))
        with self.assertRaises(SystemExit):
            parser().parse_args(["calibrate"])  # the size picks the checkpoint and the output file

    def test_planner_cem_matches_stock_cem(self):
        """Without a running cost, planner_cem.cem is mpc_utils.cem (same draws, elites, updates and returns)."""
        import torch
        from app.robo_jepa.mpc import mpc_utils
        from experiments import planner_cem
        model, state, goal, objective = _mock_world_model()
        kw = dict(rollout=3, cem_steps=4, samples=8, num_batches=2, cutoff=4, maxnorm=0.1, robot_init_std=0.1,
                  momentum_std=0.7, view_weights=[0.8, 0.2], objective=objective, device="cpu", total_steps=10)
        team = dict(proposal_distribution="gaussian", final_selection="best", stage_cost_weight=0.5)
        for options in (team, dict(final_selection="best"), dict(proposal_distribution="gaussian"),
                        dict(stage_cost_weight=0.5), {}):  # the ObstacleReach defaults, each option alone, the stock
            results = []
            for f in (mpc_utils.cem, planner_cem.cem):
                np.random.seed(5)
                results.append(f(model, state, goal, **kw, **options))
            for a, b in zip(*results):
                for x, y in zip(a, b):
                    self.assertTrue(torch.equal(x, y), options)
        np.random.seed(5)
        running = planner_cem.cem(model, state, goal, running_cost=True, **kw)
        self.assertFalse(torch.equal(running[1][-1], results[0][1][-1]))

    def test_cascade_planner_matches_planner_cem(self):
        """A draft that ranks like the target (or M >= N) keeps the target-only planner's elites, with either cost."""
        import torch
        from experiments import planner_cem
        from experiments.cascade_planner import cascade_cem
        model, state, goal, objective = _mock_world_model()
        kw = dict(rollout=3, cem_steps=4, samples=8, num_batches=2, cutoff=4, maxnorm=0.1, robot_init_std=0.1,
                  momentum_std=0.7, objective=objective, device="cpu", total_steps=10)
        for running in (False, True):
            np.random.seed(5)
            ref = planner_cem.cem(model, state, goal, running_cost=running, **kw)
            for m in (16, 8):
                np.random.seed(5)
                out = cascade_cem(model, state, goal, draft=model, draft_state=state, rescore=m, running_cost=running,
                                  **kw)
                for a, b in zip(ref, out):
                    for x, y in zip(a, b):
                        self.assertTrue(torch.equal(x, y))
        team = dict(proposal_distribution="gaussian", final_selection="best", stage_cost_weight=0.5)
        np.random.seed(5)
        ref = planner_cem.cem(model, state, goal, **kw, **team)  # the ObstacleReach defaults
        for m in (16, 8):  # all candidates re-scored; half of them, by a draft that ranks like the target
            np.random.seed(5)
            out = cascade_cem(model, state, goal, draft=model, draft_state=state, rescore=m, **kw, **team)
            for a, b in zip(ref, out):
                for x, y in zip(a, b):
                    self.assertTrue(torch.equal(x, y), m)

    def test_cascade_elites_follow_the_rescored_candidates(self):
        """With a cascade the elite count is the elite fraction of the re-scored candidates, not of all of them."""
        from unittest import mock
        base = ["run", "--task", "obstacle_reach", "--model-size", "1b", "--samples", "256", "--output", "/tmp/x"]
        self.assertEqual(ladder(parser().parse_args(base))[0]["elites"], 64)
        with mock.patch("pathlib.Path.is_file", return_value=True):
            c = ladder(parser().parse_args(base + ["--cascade-draft", "22m", "--rescore", "64"]))[0]
        self.assertEqual((c["elites"], c["rescore"], c["samples"]), (16, 64, 256))

    def test_surrogate_draft_option(self):
        base = ["run", "--task", "obstacle_reach", "--model-size", "1b", "--samples", "256", "--output", "/tmp/x"]
        c = ladder(parser().parse_args(base + ["--surrogate-draft", "--rescore", "64"]))[0]
        self.assertEqual((c["surrogate_draft"], c["rescore"], c["elites"]), (True, 64, 16))
        self.assertNotIn("cascade_draft", c)  # no second model
        self.assertNotIn("surrogate_draft", ladder(parser().parse_args(base))[0])  # older configs still --resume
        with self.assertRaises(ValueError):
            ladder(parser().parse_args(base + ["--surrogate-draft", "--rescore", "256"]))
        with self.assertRaises(ValueError):
            ladder(parser().parse_args(base + ["--surrogate-draft", "--cascade-draft", "22m"]))

    def test_surrogate_ranks_a_smooth_return(self):
        """Fitted on 64 scored candidates of a noisy quadratic return in six dimensions, the regression finds most of
        the best quarter of 256 new ones; with too few points it declines to rank."""
        import torch
        from experiments.surrogate_draft import Surrogate
        g = torch.Generator().manual_seed(0)
        optimum = torch.tensor([0.05, -0.02, 0.03, 0.0, 0.04, -0.03])
        mix = torch.randn(6, 6, generator=g)

        def returns(plans):
            x = plans[:, :, :3].reshape(len(plans), -1) - optimum
            return -((x @ mix) ** 2).sum(1) + 1e-4 * torch.randn(len(plans), generator=g)

        def sample(n):
            plans = torch.zeros(n, 2, 7)
            plans[:, :, :3] = 0.07 * torch.randn(n, 2, 3, generator=g)
            return plans

        fitted = Surrogate()
        self.assertIsNone(fitted.scores(sample(4)))
        few = sample(8)
        fitted.add(few, returns(few))
        self.assertIsNone(fitted.scores(sample(4)))  # fewer points than parameters
        seen = sample(56)
        fitted.add(seen, returns(seen))
        new = sample(256)
        best = set(returns(new).topk(64).indices.tolist())
        chosen = set(fitted.scores(new).topk(64).indices.tolist())
        self.assertGreater(len(best & chosen) / 64, 0.8)

    def test_surrogate_cascade_planner(self):
        """With every candidate scored the surrogate cascade is the stock planner; with fewer, its first iteration
        scores the first M candidates (those of a planner with N = M) and later ones are chosen by the regression."""
        import torch
        from experiments import planner_cem
        from experiments.cascade_planner import cascade_cem
        model, state, goal, objective = _mock_world_model()
        team = dict(proposal_distribution="gaussian", final_selection="best", stage_cost_weight=0.5)
        kw = dict(rollout=2, cem_steps=4, samples=8, cutoff=8, maxnorm=0.1, robot_init_std=0.1, momentum_std=0.3,
                  objective=objective, device="cpu", total_steps=10, **team)
        np.random.seed(5)
        ref = planner_cem.cem(model, state, goal, num_batches=8, **kw)
        np.random.seed(5)
        out = cascade_cem(model, state, goal, draft=None, draft_state=None, surrogate=True, rescore=64, num_batches=8,
                          **kw)
        for a, b in zip(ref, out):
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))
        np.random.seed(5)
        small = planner_cem.cem(model, state, goal, num_batches=4, **kw)  # N = 32
        np.random.seed(5)
        stats = []
        out = cascade_cem(model, state, goal, draft=None, draft_state=None, surrogate=True, rescore=32, num_batches=8,
                          stats=stats, **kw)
        self.assertTrue(torch.equal(out[1][0], small[1][0]))  # first iteration: the first 32 of the 64 candidates
        self.assertEqual([s["chosen_by"] for s in stats], ["order", "surrogate", "surrogate", "surrogate"])
        self.assertEqual([s["rescored"] for s in stats], [32] * 4)

    def test_running_cost_scorer(self):
        """Final-step objective = mpc_utils.cem's single-goal scoring; the running cost also scores earlier steps."""
        import torch
        from experiments.planner_cem import Scorer
        model, state, goal, objective = _mock_world_model()
        plans = torch.rand(6, 3, 7)
        final = Scorer(model, state, goal, objective, 4, 2, "cpu", True)(plans)
        running = Scorer(model, state, goal, objective, 4, 2, "cpu", True, running=True)(plans)
        self.assertEqual(tuple(final.shape), (6, 3, 2))
        self.assertTrue((final[:, :2] == 0).all())
        self.assertTrue(torch.allclose(final[:, 2], running[:, 2]))
        expect = -(1 - plans.sum(-1).cumsum(1)).abs()
        self.assertTrue(torch.allclose(running[..., 0], expect))

    def test_cascade_draft_checkpoint_and_quant(self):
        """A draft from a custom checkpoint directory (a distilled draft), and a draft variant of its own (e.g. an
        fp16 draft under an int8 target). Without the options the draft is the released file in the target's variant."""
        from unittest import mock
        base = ["run", "--task", "obstacle_reach", "--samples", "64", "--output", "/tmp/x",
                "--cascade-draft", "22m", "--rescore", "16"]
        with mock.patch("pathlib.Path.is_file", return_value=True):
            default = ladder(parser().parse_args(base + ["--quant", "w8a8_fused"]))[0]
            custom = ladder(parser().parse_args(base + ["--cascade-draft-checkpoint", "/tmp/ckpt"]))[0]
            mixed = ladder(parser().parse_args(base + ["--quant", "w8a8_fused", "--cascade-draft-quant", "fp16"]))[0]
        self.assertEqual(default["cascade_draft_quant"], "w8a8_fused")
        self.assertNotIn("cascade_draft_checkpoint", default)  # older configs still --resume
        self.assertTrue(default["cascade_draft_dir"].endswith("wm-scaling-22m-norms"))
        self.assertEqual((custom["cascade_draft_dir"], custom["cascade_draft_weights"],
                          custom["cascade_draft_checkpoint"]), ("/tmp/ckpt", "world_model.pth.tar", "/tmp/ckpt"))
        self.assertEqual((mixed["quant"], mixed["cascade_draft_quant"]), ("w8a8_fused", "fp16"))
        for extra in (["--cascade-draft-checkpoint", "/tmp/ckpt"], ["--cascade-draft-quant", "fp16"]):
            with self.assertRaises(ValueError):  # both need a draft model
                ladder(parser().parse_args(base[:7] + extra))
        with self.assertRaises(FileNotFoundError):
            ladder(parser().parse_args(base + ["--cascade-draft-checkpoint", "/nonexistent/ckpt"]))

    def test_hardware_versions_name_the_gpu_stack(self):
        """hardware.json says which GPU stack ran: CUDA on NVIDIA, ROCm (HIP) on AMD; the other is None."""
        import torch
        from experiments.instrument import versions
        v = versions()
        self.assertEqual(v["torch"], torch.__version__)
        self.assertEqual(v["cuda"], torch.version.cuda)
        self.assertEqual(v["rocm"], getattr(torch.version, "hip", None))
        self.assertIn("gpu", v)

    def test_hardware_versions_record_the_rope_mode(self):
        """hardware.json names the RoPE path the planner ran (RJ_ROPE; the reference path is "off")."""
        from app.robo_jepa.robo_jepa.models.utils import modules
        from experiments.instrument import versions
        self.assertEqual(versions()["rope"], modules.ROPE_MODE)

    def test_save_contexts_option(self):
        self.assertTrue(config("--save-contexts")["save_contexts"])
        self.assertNotIn("save_contexts", config())  # older configs still --resume
        with self.assertRaises(ValueError):  # the recorder is for the target-only planner
            config("--save-contexts", "--surrogate-draft", "--rescore", "8")

    def test_context_snapshot(self):
        """What a decision started from, as CPU copies: enough to rebuild any model's KV-cached state later."""
        import torch
        from types import SimpleNamespace
        from experiments.cascade_planner import DraftContext
        ctx = DraftContext()
        ctx.recording = True
        ctx.records = [(torch.ones(1, 1, 7), torch.zeros(1, 1, 2, 3), torch.zeros(1, 1, 7)),
                       (torch.ones(1, 1, 7) * 2, torch.ones(1, 1, 2, 3), None)]
        state = SimpleNamespace(cache=object(), features=torch.full((1, 1, 2, 3), 5.0), states=torch.ones(1, 1, 7),
                                view_map=torch.tensor([[0, 2]]), embodiment_ids=torch.tensor([[3]]))
        snap = ctx.snapshot(state)
        self.assertFalse(ctx.recording)  # the warm-up is over once a decision reads it
        self.assertEqual([float(w["action"].mean()) for w in snap["warmup"]], [1.0, 2.0])
        self.assertEqual(float(snap["warmup"][1]["features"].mean()), 1.0)
        self.assertIsNone(snap["warmup"][1]["states"])
        self.assertEqual((float(snap["features"].mean()), float(snap["states"].mean())), (5.0, 1.0))
        self.assertEqual((snap["view_map"].tolist(), snap["embodiment_ids"].tolist()), ([[0, 2]], [[3]]))
        state.features += 1  # the snapshot is a copy
        self.assertEqual(float(snap["features"].mean()), 5.0)
        state.cache = None  # a decision without warm-up: the state is just its features
        self.assertEqual(ctx.snapshot(state)["warmup"], [])

    def test_planner_cem_trace(self):
        """`trace` collects every iteration's candidates and their per-step, per-view rewards, and changes nothing."""
        import torch
        from experiments import planner_cem
        model, state, goal, objective = _mock_world_model()
        kw = dict(rollout=2, cem_steps=3, samples=8, num_batches=2, cutoff=4, maxnorm=0.1, robot_init_std=0.1,
                  momentum_std=0.3, objective=objective, device="cpu", total_steps=10,
                  proposal_distribution="gaussian", final_selection="best", stage_cost_weight=0.5)
        np.random.seed(5)
        ref = planner_cem.cem(model, state, goal, **kw)
        np.random.seed(5)
        trace = []
        out = planner_cem.cem(model, state, goal, trace=trace, **kw)
        for a, b in zip(ref, out):
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))
        self.assertEqual([(tuple(t["plans"].shape), tuple(t["rewards"].shape)) for t in trace],
                         [((16, 2, 7), (16, 2, 2))] * 3)
        scorer = planner_cem.Scorer(model, state, goal, objective, 8, 1, "cpu", True, False, 0.5)
        self.assertTrue(torch.equal(scorer(trace[1]["plans"]), trace[1]["rewards"]))
        self.assertFalse(torch.equal(trace[0]["plans"], trace[1]["plans"]))


def _mock_world_model():
    """A world model whose features [b, 1, V=2, 1, 1, 1] move by the summed action, with goal features 1."""
    import torch

    class State:
        def __init__(self, features):
            self.features = features

        def repeat(self, b):
            return State(self.features.repeat(b, 1, 1, 1, 1, 1))

        def to(self, device):
            return State(self.features.clone())

    class Model:
        def step(self, action, hist, **_):
            scale = torch.tensor([1.0, 0.5]).reshape(1, 1, 2, 1, 1, 1)  # views move at different rates
            hist = State(hist.features + action.sum(-1).reshape(-1, 1, 1, 1, 1, 1) * scale)
            return hist.features, hist

    goal = torch.ones(1, 1, 2, 1, 1, 1)
    objective = lambda g, p: -(g - p).abs().mean(-1)  # noqa: E731  [b, 1, V]
    return Model(), State(torch.zeros(1, 1, 2, 1, 1, 1)), goal, objective


if __name__ == "__main__":
    unittest.main()
