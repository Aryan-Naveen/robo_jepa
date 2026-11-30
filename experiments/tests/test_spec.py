# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""CPU-only tests of the speculative-decoding experiments (no checkpoints, no simulator)."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.runner import ladder, parser


def seed(n=0):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def toy_step(sign=1.0):
    """A stand-in for WorldModel.step: the frame moves with the commanded translation."""
    from app.robo_jepa.world_model import WorldModelState

    def step(action, state, no_grad=True, device="cpu", use_cache=True, batch=100):
        shift = (action[:, :, :3] * torch.tensor([1.0, -0.5, 0.25])).sum(-1).view(-1, 1, 1, 1, 1, 1)
        feats = state.features + sign * shift
        return feats, WorldModelState(features=feats, actions=state.actions, states=state.states,
                                      view_map=state.view_map, embodiment_ids=state.embodiment_ids)
    return step


def toy_problem():
    from app.robo_jepa.world_model import WorldModelState
    g = torch.Generator().manual_seed(3)
    state = WorldModelState.from_features(features=torch.randn(1, 1, 2, 3, 4, 8, generator=g))
    goal = state.features + 0.4
    kwargs = dict(rollout=3, cem_steps=4, samples=8, num_batches=2, cutoff=4, device="cpu", action_repeat=2,
                  maxnorm=0.3, robot_init_std=0.3, gripper_init_std=0.8, momentum_std=0.7, view_weights=[0.5, 0.5],
                  total_steps=18, global_step=0, translation_only=True)
    return state, goal, kwargs


class SpecPlannerTest(unittest.TestCase):
    def planner(self, mode, tmp, draft_sign=1.0, top_m=16):
        from app.robo_jepa.mpc import mpc_utils
        from experiments.spec_planner import SpecPlanner
        p = SpecPlanner(mode, tmp, mpc_utils.cem, loader=None)
        p.top_m = top_m
        p.draft = SimpleNamespace(step=toy_step(draft_sign))
        return p

    def test_target_mode_reproduces_stock_cem(self):
        from app.robo_jepa.mpc import mpc_utils
        state, goal, kwargs = toy_problem()
        seed()
        ref = mpc_utils.cem(None, state, goal, step_func=toy_step(), **kwargs)
        ref_stream = np.random.get_state()[1].copy()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            mine = self.planner("target", tmp).cem(None, state, goal, step_func=toy_step(), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
        self.assertTrue((np.random.get_state()[1] == ref_stream).all())
        for a, b in zip(ref[1] + ref[2] + ref[0], mine[1] + mine[2] + mine[0]):
            self.assertTrue(torch.allclose(a, b, atol=1e-6), (a, b))
        self.assertEqual(stats["target_candidates"], 4 * 16)
        self.assertEqual(stats["draft_candidates"], 0)

    def test_chunked_target_scores_the_same_candidates(self):
        state, goal, kwargs = toy_problem()
        results = []
        for chunk in (0, 3):  # 0: the planner's batch (8); 3: uneven chunks across batch boundaries
            with tempfile.TemporaryDirectory() as tmp:
                seed()
                planner = self.planner("target", tmp)
                planner.chunk = chunk
                results.append(planner.cem(None, state, goal, step_func=toy_step(), **kwargs))
        for a, b in zip(results[0][1] + results[0][2], results[1][1] + results[1][2]):
            self.assertTrue(torch.allclose(a, b, atol=1e-6), (a, b))

    def test_shadow_mode_plans_like_target_and_logs_agreement(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            ref = self.planner("target", tmp).cem(None, state, goal, step_func=toy_step(), **kwargs)
            ref_stream = np.random.get_state()[1].copy()
        logs = {}
        for sign in (1.0, -1.0):  # a draft equal to the target, then one that ranks the other way round
            with tempfile.TemporaryDirectory() as tmp:
                seed()
                mine = self.planner("shadow", tmp, draft_sign=sign).cem(None, state, goal, step_func=toy_step(), **kwargs)
                logs[sign] = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
            self.assertTrue((np.random.get_state()[1] == ref_stream).all())
            for a, b in zip(ref[1] + ref[2], mine[1] + mine[2]):
                self.assertTrue(torch.allclose(a, b, atol=1e-6), (a, b))
        self.assertEqual(len(logs[1.0]["shadow"]), kwargs["cem_steps"])
        self.assertTrue(all(e["recall@4"] == 1.0 and e["spearman"] > 0.999 for e in logs[1.0]["shadow"]))
        self.assertLess(min(e["spearman"] for e in logs[-1.0]["shadow"]), 0.9)  # a different draft is seen as one
        self.assertEqual(logs[1.0]["draft_candidates"], logs[1.0]["target_candidates"])

    def test_shadow_mode_logs_further_drafts_without_changing_the_plan(self):
        state, goal, kwargs = toy_problem()
        runs = {}
        for extra in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                seed()
                planner = self.planner("shadow", tmp)
                if extra:
                    planner.extra = {"reversed": SimpleNamespace(step=toy_step(-1.0))}
                plan = planner.cem(None, state, goal, step_func=toy_step(), **kwargs)
                runs[extra] = plan, json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]["shadow"]
        for a, b in zip(runs[False][0][1] + runs[False][0][2], runs[True][0][1] + runs[True][0][2]):
            self.assertTrue(torch.allclose(a, b, atol=1e-6), (a, b))
        rows = runs[True][1]
        self.assertEqual([r["draft"] for r in rows], ["draft", "reversed"] * kwargs["cem_steps"])
        self.assertEqual([r for r in rows if r["draft"] == "draft"], runs[False][1])
        self.assertLess(min(r["spearman"] for r in rows if r["draft"] == "reversed"), 0.9)

    def test_shadow_draft_with_8bit_attention_patches_only_its_own_forwards(self):
        try:
            from experiments import sage_attn
            import sageattention  # noqa: F401
        except ImportError:
            self.skipTest("sageattention is not installed")
        from app.robo_jepa.robo_jepa.models.utils import modules
        state, goal, kwargs = toy_problem()
        seen = {"int8": set(), "other": set()}

        def watching(name, inner):
            def step(*args, **kw):
                seen[name].add(modules.attention is sage_attn._attention)
                return inner(*args, **kw)
            return step

        with tempfile.TemporaryDirectory() as tmp:
            seed()
            planner = self.planner("shadow", tmp)
            planner.chunk = 3
            planner.extra = {"int8": SimpleNamespace(step=watching("int8", toy_step()))}
            planner.sage = {"int8"}
            planner.cem(None, state, goal, step_func=watching("other", toy_step()), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
        self.assertEqual(seen, {"int8": {True}, "other": {False}})
        self.assertFalse(modules.attention is sage_attn._attention)
        rows = [r for r in stats["shadow"] if r["draft"] == "int8"]
        self.assertEqual(len(rows), kwargs["cem_steps"])
        self.assertTrue(all(r["spearman"] > 0.999 for r in rows))  # the same toy model, scored in chunks of 3
        self.assertGreater(stats["extra_s"]["int8"], 0.0)

    def test_check_mode_reports_no_difference(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            self.planner("check", tmp).cem(None, state, goal, step_func=toy_step(), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
        self.assertLess(stats["check_mean_max_abs_diff"], 1e-6)
        self.assertLess(stats["check_std_max_abs_diff"], 1e-6)
        self.assertTrue(stats["check_same_random_stream"])

    def test_cascade_that_rescores_everything_equals_target(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            ref = self.planner("target", tmp).cem(None, state, goal, step_func=toy_step(), **kwargs)
            seed()
            # the draft ranks candidates backwards; with every candidate re-scored it cannot matter
            mine = self.planner("cascade", tmp, draft_sign=-1.0, top_m=16).cem(None, state, goal, step_func=toy_step(),
                                                                              **kwargs)
        for a, b in zip(ref[1] + ref[2], mine[1] + mine[2]):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_cascade_rescores_only_top_m(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            ref = self.planner("target", tmp).cem(None, state, goal, step_func=toy_step(), **kwargs)
            seed()
            good = self.planner("cascade", tmp, top_m=8).cem(None, state, goal, step_func=toy_step(), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
            seed()
            bad = self.planner("cascade", tmp, draft_sign=-1.0, top_m=8).cem(None, state, goal, step_func=toy_step(),
                                                                            **kwargs)
        self.assertEqual((stats["draft_candidates"], stats["target_candidates"]), (4 * 16, 4 * 8))
        # a draft identical to the target keeps the target's elites, so the plan is unchanged
        self.assertTrue(torch.allclose(ref[1][-1], good[1][-1], atol=1e-6))
        # a draft that ranks backwards hides them
        self.assertFalse(torch.allclose(ref[1][-1], bad[1][-1], atol=1e-3))

    def test_draft_then_target_uses_each_model(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            p = self.planner("draft_then_target", tmp)
            p.target_iters = 1
            p.cem(None, state, goal, step_func=toy_step(), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
        self.assertEqual((stats["draft_candidates"], stats["target_candidates"]), (3 * 16, 1 * 16))

    def test_draft_first_iterations(self):
        state, goal, kwargs = toy_problem()
        with tempfile.TemporaryDirectory() as tmp:
            seed()
            p = self.planner("draft_then_target", tmp)
            p.draft_iters = 1  # of the toy problem's four CEM iterations
            p.cem(None, state, goal, step_func=toy_step(), **kwargs)
            stats = json.loads((Path(tmp) / "spec.json").read_text())["decisions"][0]
        self.assertEqual((stats["draft_candidates"], stats["target_candidates"]), (1 * 16, 3 * 16))

    def test_runner_config(self):
        base = ladder(parser().parse_args(["run", "--output", "/tmp/test-spec", "--samples", "64"]))[0]
        self.assertNotIn("spec", base)  # stock runs are unchanged, so older configs still --resume
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "wm-scaling-50m-norms"
            d.mkdir()
            (d / "cooldown_50m_120k.pth.tar").write_bytes(b"")
            args = ["run", "--output", "/tmp/test-spec", "--samples", "64", "--models-dir", tmp, "--spec", "cascade"]
            c = ladder(parser().parse_args(args + ["--spec-top-m", "16"]))[0]
            self.assertEqual((c["spec"], c["draft_size"], c["spec_top_m"], c["draft_weights"]),
                             ("cascade", "50m", 16, "cooldown_50m_120k.pth.tar"))
            with self.assertRaises(ValueError):
                ladder(parser().parse_args(args + ["--spec-top-m", "128"]))
            with self.assertRaises(FileNotFoundError):
                ladder(parser().parse_args(args + ["--draft-size", "22m"]))


class SpecMetricsTest(unittest.TestCase):
    def test_rank_agreement(self):
        from experiments.spec_fidelity import pair_metrics, spearman
        g = torch.Generator().manual_seed(0)
        cost = torch.rand(64, generator=g)
        xyz = torch.rand(64, 5, 3, generator=g)
        kind = torch.tensor([0] + [1] * 31 + [2] * 32)
        self.assertAlmostEqual(spearman(cost, cost * 3 + 1), 1.0, places=5)
        self.assertAlmostEqual(spearman(cost, -cost), -1.0, places=5)
        same = pair_metrics(cost, cost, xyz, kind, [4, 8, 16])
        self.assertEqual((same["recall@4"], same["top1"], same["regret"], same["plan_shift_cm@4"]), (1.0, 1.0, 0.0, 0.0))
        flipped = pair_metrics(-cost, cost, xyz, kind, [4, 8, 16])
        self.assertEqual(flipped["recall@16"], 0.0)
        self.assertGreater(flipped["regret"], 1.0)

    def test_candidates(self):
        from experiments.spec_fidelity import candidates
        true = torch.zeros(10, 64)
        true[:, :3] = 0.05
        true[:, 3:7] = 0.2
        cand, kind = candidates(true, 64, 0.03, 0.15, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(cand[0], true))
        self.assertTrue(torch.equal(cand[:, :, 3:], true[None, :, 3:].expand(64, -1, -1)))  # rotation, gripper kept
        self.assertLessEqual(float((cand[1:32, :, :3] - 0.05).norm(dim=-1).max()), 0.03 + 1e-6)
        self.assertLessEqual(float(cand[32:, :, :3].norm(dim=-1).max()), 0.15 + 1e-6)
        self.assertEqual(kind.tolist(), [0] + [1] * 31 + [2] * 32)

    def test_errors_and_costs(self):
        from experiments.spec_rollout import goal_cost, halving, rel_l1
        b = torch.ones(2, 3, 2, 2, 2, 4)
        self.assertTrue(torch.allclose(rel_l1(b * 1.1, b), torch.full((2, 3), 0.1), atol=1e-6))
        cost, per_view = goal_cost(torch.zeros(5, 2, 2, 2, 4), torch.ones(1, 2, 2, 2, 4))
        self.assertTrue(torch.allclose(cost, torch.ones(5)))
        self.assertEqual(tuple(per_view.shape), (5, 2))
        seen = []

        def fn(sl):
            if sl.stop - sl.start > 2:
                raise torch.OutOfMemoryError()
            seen.append((sl.start, sl.stop))
            return sl.stop - sl.start
        res, chunk = halving(fn, 8)
        self.assertEqual((sum(res), chunk, seen), (8, 2, [(0, 2), (2, 4), (4, 6), (6, 8)]))

    def test_cost_analysis(self):
        from experiments.spec_cost import analyse, best_case_speedup

        def row(size, step, per_frame):
            return {"size": size, "batch": 16, "step_ms": [step] * 4, "step_ms_min": [step] * 4,
                    "forward_ms": [step] * 4, "forward_ms_min": [step] * 4,
                    "parallel_ms": {str(t): per_frame * t for t in range(1, 6)},
                    "parallel_ms_min": {str(t): per_frame * t for t in range(1, 6)},
                    "parallel_peak_mb": {str(t): 1.0 for t in range(1, 6)}}
        an = analyse({"rows": [row("50m", 10.0, 10.0), row("1b", 100.0, 100.0)]})
        self.assertAlmostEqual(an[("1b", 16)]["ratio_ideal"][4], 1.0)
        self.assertAlmostEqual(an[("1b", 16)]["ratio_today"][4], 1.25)
        # a saturated GPU: the verify pass costs as much as the steps it replaces, so the draft is pure overhead
        self.assertAlmostEqual(best_case_speedup(an, "50m", "1b", 16, 4, "ideal"), 400 / 440)
        cheap = analyse({"rows": [row("50m", 10.0, 10.0), row("1b", 100.0, 25.0)]})
        self.assertGreater(best_case_speedup(cheap, "50m", "1b", 16, 4, "ideal"), 2.0)


if __name__ == "__main__":
    unittest.main()
