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
