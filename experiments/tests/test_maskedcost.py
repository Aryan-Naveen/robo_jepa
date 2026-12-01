# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""CPU-only unit tests for experiments/maskedcost.py and experiments/tokencost.py. No GPU, no checkpoints."""

import unittest

import torch

from experiments.maskedcost import (delta_weights, elites_kept, masked_l1, population, same_best, score, spearman,
                                    stock_l1, variance_weights)
from experiments.tokencost import break_even_m

V, H, W, C = 2, 3, 4, 5          # tiny stand-ins for 2 views, a 15x20 grid and 1664 channels
P = H * W


def feats(n, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1, V, H, W, C, generator=g) * scale


class RankMetricsTest(unittest.TestCase):
    def test_spearman_perfect_and_reversed(self):
        a = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(spearman(a, a), 1.0, places=5)
        self.assertAlmostEqual(spearman(a, -a), -1.0, places=5)

    def test_spearman_is_rank_based_not_value_based(self):
        a = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(spearman(a, a.exp()), 1.0, places=5)   # monotone map leaves ranks alone

    def test_elites_kept_bounds(self):
        tgt = torch.tensor([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
        self.assertEqual(elites_kept(tgt, tgt, n_elites=2, top_m=2), 1.0)        # identical ranking
        self.assertEqual(elites_kept(tgt, -tgt, n_elites=2, top_m=2), 0.0)       # reversed
        self.assertEqual(elites_kept(tgt, -tgt, n_elites=2, top_m=6), 1.0)       # top_m = everything

    def test_same_best(self):
        a = torch.tensor([3.0, 1.0, 2.0])
        self.assertEqual(same_best(a, torch.tensor([5.0, 0.0, 1.0])), 1.0)
        self.assertEqual(same_best(a, torch.tensor([0.0, 5.0, 1.0])), 0.0)


class MaskedObjectiveTest(unittest.TestCase):
    """The contract: same signature as mpc_utils.l1, inputs [..., V, H*W*C], output [..., V], higher is better."""

    def test_uniform_weights_reproduce_stock_l1(self):
        goal, pred = feats(1), feats(7, seed=1)
        a, b = goal.flatten(3, 5), pred.flatten(3, 5)
        uniform = torch.ones(V, P)
        torch.testing.assert_close(masked_l1(uniform, C)(a, b), stock_l1(a, b), rtol=1e-5, atol=1e-6)

    def test_output_shape_and_sign(self):
        goal, pred = feats(1), feats(5, seed=2)
        out = masked_l1(torch.ones(V, P), C)(goal.flatten(3, 5), pred.flatten(3, 5))
        self.assertEqual(tuple(out.shape), (5, 1, V))
        self.assertTrue((out <= 0).all())                                 # negative mean |.|
        exact = masked_l1(torch.ones(V, P), C)(goal.flatten(3, 5), goal.flatten(3, 5))
        self.assertAlmostEqual(float(exact.max()), 0.0, places=6)         # a perfect match scores 0

    def test_mask_ignores_unselected_patches(self):
        """The whole point: a difference confined to masked-out patches must not move the score."""
        goal = feats(1)
        pred = goal.repeat(2, 1, 1, 1, 1, 1).clone()
        w = torch.zeros(V, P)
        w[:, 0] = 1.0                                   # keep patch 0 only
        pred[1, 0, :, H - 1, W - 1, :] += 100.0         # perturb a patch that is NOT patch 0
        obj = masked_l1(w, C)
        out = obj(goal.flatten(3, 5), pred.flatten(3, 5))
        torch.testing.assert_close(out[0], out[1], rtol=1e-5, atol=1e-6)
        # ... whereas the stock cost is dominated by it
        stock = stock_l1(goal.flatten(3, 5), pred.flatten(3, 5))
        self.assertLess(float(stock[1].mean()), float(stock[0].mean()) - 1.0)

    def test_mask_keeps_selected_patches(self):
        goal = feats(1)
        pred = goal.repeat(2, 1, 1, 1, 1, 1).clone()
        w = torch.zeros(V, P)
        w[:, 0] = 1.0
        pred[1, 0, :, 0, 0, :] += 100.0                 # perturb patch 0, which IS selected
        out = masked_l1(w, C)(goal.flatten(3, 5), pred.flatten(3, 5))
        self.assertLess(float(out[1].mean()), float(out[0].mean()) - 1.0)

    def test_1d_weights_broadcast_over_views(self):
        goal, pred = feats(1), feats(3, seed=4)
        w1 = torch.rand(P)
        a, b = goal.flatten(3, 5), pred.flatten(3, 5)
        torch.testing.assert_close(masked_l1(w1, C)(a, b), masked_l1(w1.expand(V, P), C)(a, b))

    def test_scale_invariance_of_weights(self):
        goal, pred = feats(1), feats(3, seed=5)
        w = torch.rand(V, P) + 0.1
        a, b = goal.flatten(3, 5), pred.flatten(3, 5)
        torch.testing.assert_close(masked_l1(w, C)(a, b), masked_l1(w * 7.5, C)(a, b), rtol=1e-4, atol=1e-6)

    def test_score_reduces_to_one_number_per_candidate(self):
        goal, pred = feats(1), feats(6, seed=6)
        s = score(goal, pred, stock_l1, C)
        self.assertEqual(tuple(s.shape), (6,))


class MaskBuildersTest(unittest.TestCase):
    def test_delta_weights_select_the_changed_patches(self):
        context = torch.zeros(1, 1, V, H, W, C)
        goal = context.clone()
        goal[0, 0, :, 1, 2, :] = 5.0                     # exactly one patch differs
        w = delta_weights(goal, context, keep=1.0 / P)
        self.assertEqual(tuple(w.shape), (V, P))
        changed = 1 * W + 2
        for v in range(V):
            self.assertAlmostEqual(float(w[v, changed]), 1.0, places=5)
            self.assertAlmostEqual(float(w[v].sum()), 1.0, places=5)

    def test_delta_weights_are_candidate_independent(self):
        """It must depend only on (goal, context) -- that is what keeps it honest as a planner cost."""
        context, goal = feats(1, seed=7), feats(1, seed=8)
        w1 = delta_weights(goal, context, keep=0.25)
        w2 = delta_weights(goal, context, keep=0.25)
        torch.testing.assert_close(w1, w2)

    def test_delta_weights_soft_is_a_distribution(self):
        context, goal = feats(1, seed=9), feats(1, seed=10)
        w = delta_weights(goal, context, soft=True)
        self.assertTrue((w >= 0).all())
        torch.testing.assert_close(w.sum(-1), torch.ones(V))

    def test_delta_weights_keep_fraction_is_respected(self):
        context, goal = feats(1, seed=11), feats(1, seed=12)
        w = delta_weights(goal, context, keep=0.5)
        self.assertEqual(int((w[0] > 0).sum()), max(1, round(0.5 * P)))

    def test_variance_weights_find_where_candidates_disagree(self):
        preds = torch.zeros(8, 1, V, H, W, C)
        preds[:, 0, :, 2, 3, :] = torch.arange(8).float()[:, None, None]   # only this patch varies
        w = variance_weights(preds, keep=1.0 / P)
        self.assertAlmostEqual(float(w[0, 2 * W + 3]), 1.0, places=5)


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

    def test_rotation_and_gripper_are_zero(self):
        cand = population(torch.randn(5, 7), 8, "broad", seed=2)
        self.assertAlmostEqual(float(cand[..., 3:].abs().max()), 0.0, places=7)


class BreakEvenTest(unittest.TestCase):
    """A cascade costs draft + M/N of the target; below 1.0 it saves."""

    def test_cheap_draft_allows_a_large_m(self):
        self.assertEqual(break_even_m(0.07, 64), 59)       # Michal's 22M draft
        self.assertEqual(break_even_m(0.50, 64), 32)

    def test_expensive_draft_never_saves(self):
        self.assertIsNone(break_even_m(1.0, 64))
        self.assertIsNone(break_even_m(1.2, 64))

    def test_a_draft_just_under_one_saves_only_a_sliver(self):
        self.assertIsNone(break_even_m(0.99, 64))          # 0.64 -> int 0 -> no usable M
        self.assertEqual(break_even_m(0.95, 64), 3)


if __name__ == "__main__":
    unittest.main()
