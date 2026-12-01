# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""CPU-only unit tests for experiments/tokendraft.py. No GPU, no checkpoints."""

import unittest

import torch

from experiments.tokendraft import (aggregate, break_even_m, elites_kept, l1_score, population, regret_rank,
                                    same_best, spearman, table)

V, H, W, C = 2, 3, 4, 5


def feats(n, seed=0, views=V):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, views, H, W, C, generator=g)


class RankMetricsTest(unittest.TestCase):
    def test_spearman_perfect_and_reversed(self):
        a = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(spearman(a, a), 1.0, places=5)
        self.assertAlmostEqual(spearman(a, -a), -1.0, places=5)

    def test_spearman_ignores_monotone_rescaling(self):
        a = torch.tensor([0.5, 1.0, 2.0, 8.0])
        self.assertAlmostEqual(spearman(a, a.log()), 1.0, places=5)

    def test_elites_kept_against_the_random_baseline(self):
        tgt = torch.arange(64).float()
        self.assertEqual(elites_kept(tgt, tgt, n_elites=4, top_m=8), 1.0)
        self.assertEqual(elites_kept(tgt, -tgt, n_elites=4, top_m=8), 0.0)
        self.assertEqual(elites_kept(tgt, tgt, n_elites=4, top_m=64), 1.0)

    def test_regret_rank_bounds(self):
        tgt = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
        self.assertEqual(regret_rank(tgt, tgt), 0)                      # draft picks the target's best
        self.assertEqual(regret_rank(tgt, -tgt), 4)                     # draft picks the target's worst
        self.assertEqual(regret_rank(tgt, torch.tensor([0.0, 9.0, 0.0, 0.0, 0.0])), 1)

    def test_same_best(self):
        a = torch.tensor([3.0, 1.0, 2.0])
        self.assertEqual(same_best(a, torch.tensor([5.0, 0.0, 1.0])), 1.0)
        self.assertEqual(same_best(a, torch.tensor([0.0, 5.0, 1.0])), 0.0)


class ScoreTest(unittest.TestCase):
    def test_perfect_match_scores_zero_and_is_the_maximum(self):
        goal = feats(1)
        pred = torch.cat([goal, goal + 1.0], dim=0)
        s = l1_score(goal, pred)
        self.assertEqual(tuple(s.shape), (2,))
        self.assertAlmostEqual(float(s[0]), 0.0, places=5)
        self.assertLess(float(s[1]), float(s[0]))

    def test_one_view_draft_is_scored_against_the_goals_first_view(self):
        """A one-view draft must be compared with view 0 of the two-view goal, not padded or broadcast."""
        goal = feats(1, seed=3)
        pred1 = goal[:, :, :1].clone()                      # a 'draft' that reproduces view 0 exactly
        self.assertAlmostEqual(float(l1_score(goal, pred1)[0]), 0.0, places=5)
        pred1_bad = pred1 + 2.0
        self.assertLess(float(l1_score(goal, pred1_bad)[0]), -1.0)

    def test_one_view_score_ignores_view_one(self):
        goal = feats(1, seed=4)
        pred = goal[:, :, :1].clone()
        goal_changed = goal.clone()
        goal_changed[:, :, 1] += 50.0                       # only view 1 changes
        self.assertAlmostEqual(float(l1_score(goal, pred)[0]), float(l1_score(goal_changed, pred)[0]), places=5)

    def test_score_is_monotone_in_error(self):
        goal = feats(1, seed=5)
        preds = torch.cat([goal + d for d in (0.1, 0.5, 2.0)], dim=0)
        s = l1_score(goal, preds)
        self.assertTrue(float(s[0]) > float(s[1]) > float(s[2]))


class PopulationTest(unittest.TestCase):
    def test_candidate_zero_is_the_base_action(self):
        base = torch.randn(5, 7)
        base[:, 3:] = 0
        cand = population(base, 16, "converged", seed=0)
        self.assertEqual(tuple(cand.shape), (16, 5, 7))
        torch.testing.assert_close(cand[0, :, :3], base[:, :3])

    def test_converged_is_tighter_than_broad(self):
        base = torch.zeros(5, 7)
        narrow = population(base, 64, "converged", spread=0.03, seed=1)
        wide = population(base, 64, "broad", broad=0.15, seed=1)
        self.assertLess(float(narrow[1:, :, :3].std()), float(wide[1:, :, :3].std()))

    def test_rotation_and_gripper_stay_zero(self):
        cand = population(torch.randn(5, 7), 8, "broad", seed=2)
        self.assertAlmostEqual(float(cand[..., 3:].abs().max()), 0.0, places=7)

    def test_seed_is_reproducible(self):
        base = torch.zeros(4, 7)
        torch.testing.assert_close(population(base, 32, "converged", seed=9),
                                   population(base, 32, "converged", seed=9))


class BreakEvenTest(unittest.TestCase):
    """A cascade costs draft + M/N of the target; it only saves below 1.0."""

    def test_cheap_draft_allows_a_large_m(self):
        self.assertEqual(break_even_m(0.07, 64), 59)            # Michal's 22M draft
        self.assertEqual(break_even_m(0.50, 64), 32)

    def test_a_half_cost_draft_cannot_save_at_m_equals_half(self):
        """The arithmetic that decides whether this proposal is worth anything: a draft at 0.5 with M = N/2
        costs exactly 1.0, so the saving has to come from a smaller M."""
        self.assertEqual(break_even_m(0.5, 64), 32)
        self.assertLess(0.5 + 16 / 64, 1.0)                     # M = 16 does save
        self.assertAlmostEqual(0.5 + 32 / 64, 1.0)              # M = 32 breaks even exactly

    def test_expensive_draft_never_saves(self):
        self.assertIsNone(break_even_m(1.0, 64))
        self.assertIsNone(break_even_m(1.2, 64))
        self.assertIsNone(break_even_m(0.99, 64))


class ReportingTest(unittest.TestCase):
    def row(self, sp):
        r = {"spearman": sp, "same_best": 1.0, "regret_rank": 0.0, "n": 64}
        for m in (8, 16, 32):
            r[f"elites_top{m}"] = 1.0
            r[f"random_top{m}"] = m / 64
        return r

    def test_aggregate_averages_every_field(self):
        agg = aggregate([self.row(0.2), self.row(0.8)])
        self.assertAlmostEqual(agg["spearman"], 0.5)
        self.assertAlmostEqual(agg["random_top16"], 0.25)

    def test_table_includes_the_random_baseline_row(self):
        out = table({"views 1": aggregate([self.row(0.9)])})
        self.assertIn("random ranking", out)
        self.assertIn("views 1", out)


if __name__ == "__main__":
    unittest.main()
