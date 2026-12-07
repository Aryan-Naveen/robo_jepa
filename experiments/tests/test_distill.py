# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

import unittest

import torch

from experiments import distill
from experiments.planner_cem import Scorer


class DistillTest(unittest.TestCase):
    def test_returns_match_the_planner_scorer(self):
        """The return computed from predicted frames is the planner's: stage-cost blend, view weights, L1 objective."""
        from experiments.tests.test_experiments import _mock_world_model
        model, state, goal, objective = _mock_world_model()
        plans = torch.rand(6, 2, 7)
        scored = Scorer(model, state, goal, objective, 4, 1, "cpu", True, False, 0.5)(plans)  # [n, H, V]
        hist, preds = state.repeat(6), []
        for h in range(2):
            pred, hist = model.step(plans[:, h:h + 1], hist)
            preds.append(pred)
        preds = torch.cat(preds, 1)  # [n, H, V, 1, 1, 1]
        rewards = distill.rewards(preds, goal, stage_cost_weight=0.5)
        self.assertTrue(torch.allclose(rewards, scored))
        ret = distill.returns(rewards, [0.8, 0.2])
        self.assertTrue(torch.allclose(ret, (scored.sum(1) * torch.tensor([0.8, 0.2])).sum(1)))
        final_only = distill.rewards(preds, goal, stage_cost_weight=0.0)
        self.assertTrue((final_only[:, 0] == 0).all())

    def test_rank_loss(self):
        """Zero when the student orders and spaces the candidates like the teacher (any offset), larger the more
        the teacher's best candidates are ranked down; it has a gradient."""
        g = torch.Generator().manual_seed(0)
        teacher = torch.randn(32, generator=g)
        self.assertAlmostEqual(float(distill.rank_loss(teacher + 3.0, teacher)), 0.0, places=6)
        noisy = distill.rank_loss(teacher + 0.3 * torch.randn(32, generator=g), teacher)
        reversed_ = distill.rank_loss(-teacher, teacher)
        self.assertGreater(float(noisy), 0.0)
        self.assertGreater(float(reversed_), float(noisy))
        student = torch.zeros(32, requires_grad=True)
        distill.rank_loss(student, teacher).backward()
        self.assertGreater(float(student.grad.abs().sum()), 0.0)

    def test_agreement(self):
        """Spearman, and the share of the teacher's k best that are among the student's m best."""
        teacher = torch.arange(16.0)
        same = distill.agreement(teacher * 2 + 1, teacher, m=4, k=2)
        self.assertAlmostEqual(same["spearman"], 1.0)
        self.assertEqual(same["elite_recall"], 1.0)
        self.assertEqual(same["best_kept"], 1.0)
        flipped = distill.agreement(-teacher, teacher, m=4, k=2)
        self.assertAlmostEqual(flipped["spearman"], -1.0)
        self.assertEqual(flipped["elite_recall"], 0.0)
        student = teacher.clone()
        student[15] = -1.0  # the teacher's best is ranked last by the student; its second best is kept
        half = distill.agreement(student, teacher, m=4, k=2)
        self.assertEqual((half["elite_recall"], half["best_kept"]), (0.5, 0.0))

    def test_groups_index_iterations_and_split_by_episode(self):
        """One group per (decision, CEM iteration); a group carries its context, goal, candidates and rewards."""
        episode = {"goal": torch.zeros(1, 1, 2, 1, 1, 1), "cem": {"view_weights": [1.0, 0.0], "stage_cost_weight": 0.5,
                                                               "action_repeat": 1},
                   "decisions": [{"decision": d, "features": torch.zeros(1), "warmup": [],
                                  "iterations": [{"plans": torch.zeros(8, 2, 7), "rewards": torch.zeros(8, 2, 2)}] * n}
                                 for d, n in ((1, 4), (2, 2))]}
        groups = distill.groups([("a", episode), ("b", episode)])
        self.assertEqual(len(groups), 12)
        self.assertEqual([(g["episode"], g["decision"], g["iteration"]) for g in groups[:5]],
                         [("a", 1, 0), ("a", 1, 1), ("a", 1, 2), ("a", 1, 3), ("a", 2, 0)])
        self.assertIs(groups[0]["context"], episode["decisions"][0])
        self.assertEqual(tuple(groups[0]["plans"].shape), (8, 2, 7))
        self.assertEqual(groups[0]["cem"]["stage_cost_weight"], 0.5)

    def test_paired_agreement_by_episode(self):
        """Step 1 of the decision rule: per-episode means, paired, with a bootstrap interval of the difference."""
        def rows(values):
            return [{"episode": f"e{e}", "decision": 1, "iteration": i, "spearman": v, "elite_recall": v, "best_kept": v}
                    for e, per_episode in enumerate(values) for i, v in enumerate(per_episode)]
        base = rows([[0.5, 0.7], [0.6, 0.8], [0.4, 0.6], [0.7, 0.7]])
        better = rows([[0.9, 0.9], [0.9, 1.0], [0.8, 1.0], [1.0, 0.9]])
        out = distill.paired_agreement(better, base)
        self.assertEqual(out["episodes"], 4)
        self.assertAlmostEqual(out["mean"], 0.925)
        self.assertAlmostEqual(out["reference_mean"], 0.625)
        self.assertAlmostEqual(out["difference"], 0.3)
        self.assertGreater(out["lo"], 0)
        self.assertTrue(out["improves"])
        same = distill.paired_agreement(base, base)
        self.assertFalse(same["improves"])

    def test_real_groups_chain_executed_actions_and_observed_frames(self):
        """Ground-truth control: one group per window of `horizon` executed actions. Its single plan is what the robot
        actually did after the context frame, its target the frames the simulator then showed."""
        def decision(i):  # decision i starts from frame i; its warm-up is the step that led to it (action i - 1)
            warm = [] if i == 0 else [{"action": torch.full((1, 1, 14), float(i - 1)),
                                       "features": torch.full((1, 1, 2, 1, 1, 3), float(i - 1)), "states": None}]
            return {"decision": i + 1, "features": torch.full((1, 1, 2, 1, 1, 3), float(i)), "warmup": warm,
                    "iterations": []}
        episode = {"goal": torch.zeros(1), "cem": {"action_repeat": 2, "rollout": 3},
                   "decisions": [decision(i) for i in range(4)]}
        out = distill.real_groups([("a", episode)], horizon=2)
        self.assertEqual([(g["episode"], g["decision"]) for g in out], [("a", 1), ("a", 2)])
        g = out[1]  # from the second decision: actions 1 and 2 followed it, frames 2 and 3 were observed
        self.assertIs(g["context"], episode["decisions"][1])
        self.assertEqual(tuple(g["plans"].shape), (1, 2, 14))
        self.assertEqual(g["plans"][0, :, 0].tolist(), [1.0, 2.0])
        self.assertEqual(tuple(g["target"].shape), (1, 2, 2, 1, 1, 3))
        self.assertEqual(g["target"][0, :, 0, 0, 0, 0].tolist(), [2.0, 3.0])
        self.assertEqual(len(distill.real_groups([("a", episode)])), 1)  # default horizon: the planner's rollout
        self.assertEqual(distill.real_groups([("a", episode)], horizon=4), [])
        episode["decisions"][2]["warmup"][0]["features"] += 1  # a warm-up step that does not start at the last frame
        with self.assertRaises(ValueError):
            distill.real_groups([("a", episode)], horizon=2)

    def test_context_batch_repeats_one_context_or_stacks_rows(self):
        """full_rollout's history: one context repeated for n candidates, or one row per context of a list."""
        def ctx(v, warm=1):
            frame = torch.full((1, 1, 2, 1, 1, 3), v)
            return {"features": frame, "states": torch.full((1, 1, 14), v), "view_map": torch.zeros(1, 2).long(),
                    "embodiment_ids": torch.zeros(1, 1).long(),
                    "warmup": [{"action": torch.full((1, 1, 14), v), "features": frame - 0.5,
                                "states": torch.full((1, 1, 14), v - 0.5)}] * warm}
        frames, states, actions, emb, view_map = distill.context_batch(ctx(1.0), n=3)
        self.assertEqual(tuple(frames.shape), (3, 2, 2, 1, 1, 3))
        self.assertEqual(frames[:, :, 0, 0, 0, 0].tolist(), [[0.5, 1.0]] * 3)
        self.assertEqual((tuple(states.shape), len(actions), tuple(actions[0].shape)), ((3, 2, 14), 1, (3, 1, 14)))
        self.assertEqual((tuple(emb.shape), tuple(view_map.shape)), ((3, 1), (3, 2)))
        frames, states, actions, emb, view_map = distill.context_batch([ctx(1.0), ctx(2.0)])
        self.assertEqual(frames[:, :, 0, 0, 0, 0].tolist(), [[0.5, 1.0], [1.5, 2.0]])
        self.assertEqual(states[:, -1, 0].tolist(), [1.0, 2.0])
        self.assertEqual(actions[0][:, 0, 0].tolist(), [1.0, 2.0])
        self.assertEqual((tuple(emb.shape), tuple(view_map.shape)), ((2, 1), (2, 2)))
        self.assertEqual(len(distill.context_batch(ctx(1.0, warm=0), n=2)[2]), 0)
        with self.assertRaises(ValueError):
            distill.context_batch([ctx(1.0), ctx(2.0, warm=0)])

    def test_real_error_is_the_mean_l1_per_window_in_batches_of_one_warmup_length(self):
        """Validation for a model fine-tuned on real frames (plan section 13): L1 between its rollout of each
        executed window and the frames the simulator showed, every window weighted equally."""
        def group(value, warm):
            return {"context": {"warmup": [None] * warm}, "plans": torch.zeros(1, 2, 14),
                    "target": torch.full((1, 2, 2, 1, 1, 3), value), "cem": {"action_repeat": 2}}
        calls = []

        def rollout(contexts, plans, action_repeat):  # predicts zeros, so a window's error is its target's value
            calls.append(([len(c["warmup"]) for c in contexts], tuple(plans.shape), action_repeat))
            return torch.zeros(len(contexts), 2, 2, 1, 1, 3)
        windows = [group(1.0, 0), group(2.0, 1), group(3.0, 1), group(6.0, 1)]
        self.assertAlmostEqual(distill.real_error(windows, rollout, batch=2), 3.0)
        self.assertEqual(sorted(calls), sorted([([0], (1, 2, 14), 2), ([1, 1], (2, 2, 14), 2), ([1], (1, 2, 14), 2)]))
        with self.assertRaises(ValueError):
            distill.real_error([], rollout)

    def test_checkpoint_selection_prefers_higher_recall_or_lower_real_error(self):
        """The best checkpoint so far: the highest validation elite recall, or the lowest validation real-frame
        error; a tie counts as an improvement (the later checkpoint is kept), and the first value always does."""
        self.assertTrue(distill.improves("elite_recall", 0.9, 0.8))
        self.assertFalse(distill.improves("elite_recall", 0.7, 0.8))
        self.assertTrue(distill.improves("real_error", 0.2, 0.3))
        self.assertFalse(distill.improves("real_error", 0.4, 0.3))
        self.assertTrue(distill.improves("elite_recall", 0.8, 0.8))
        self.assertTrue(distill.improves("real_error", 0.3, 0.3))
        self.assertTrue(distill.improves("real_error", 0.4, None))
        with self.assertRaises(ValueError):
            distill.improves("loss", 0.1, 0.2)

    def test_group_agreement_ranks_against_a_groups_reference_when_it_has_one(self):
        """A draft distilled from a teacher other than the one that saved the data is validated against that
        teacher's returns (`reference`, one per candidate); without one, against the saved rewards."""
        n = 8
        group = {"episode": "a", "decision": 1, "iteration": 0, "context": None, "goal": torch.zeros(1, 1, 1, 1, 1, 1),
                 "cem": {"action_repeat": 1, "stage_cost_weight": 0.0, "view_weights": [1.0]},
                 "plans": torch.zeros(n, 1, 7),
                 "rewards": -torch.arange(n - 1, -1, -1.0).reshape(n, 1, 1)}  # the saved target prefers the last
        stock = distill.cached_rollout
        # the draft's predicted frame is i for candidate i, so with a zero goal it prefers the first candidate
        distill.cached_rollout = lambda model, context, plans, device, action_repeat: torch.arange(
            float(len(plans))).reshape(-1, 1, 1, 1, 1, 1)
        try:
            saved = distill.group_agreement(None, [group], n, 4, 2, device="cpu")[0]
            own = distill.group_agreement(None, [dict(group, reference=-torch.arange(float(n)))], n, 4, 2,
                                          device="cpu")[0]
        finally:
            distill.cached_rollout = stock
        self.assertAlmostEqual(saved["spearman"], -1.0)
        self.assertEqual(saved["elite_recall"], 0.0)
        self.assertAlmostEqual(own["spearman"], 1.0)
        self.assertEqual((own["elite_recall"], own["best_kept"]), (1.0, 1.0))

    def test_cascade_sizes(self):
        """M and k of a ranking evaluation: by default the ObstacleReach cascade's (M = N / 4, a quarter of M as
        elites, at least 4, at most M / 2); a setting with fixed counts passes its own."""
        self.assertEqual(distill.cascade_sizes(64), (16, 4))
        self.assertEqual(distill.cascade_sizes(16), (4, 2))
        self.assertEqual(distill.cascade_sizes(256), (64, 16))
        self.assertEqual(distill.cascade_sizes(128, rescore=32, elites=4), (32, 4))
        self.assertEqual(distill.cascade_sizes(128, rescore=32), (32, 8))


if __name__ == "__main__":
    unittest.main()
