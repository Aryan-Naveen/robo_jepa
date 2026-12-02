# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""A cascade without a draft model (`run --surrogate-draft --rescore M`).

The planner searches a small space: `rollout` actions of three translation components each (six numbers on the
ObstacleReach defaults). Within one decision every CEM iteration scores candidates near those of the iteration
before, and the target's score is a smooth function of the action sequence there. So the candidates the target
scores can be chosen by a regression of the target's own earlier scores on the action sequence, instead of by a
second world model:

    iteration 0 of a decision   the target scores the first M candidates (nothing has been scored yet); these are
                                the candidates of a planner with N = M
    later iterations            a quadratic ridge regression, fitted on every candidate the target has scored in
                                this decision, ranks all N new candidates; the target scores its top M

The regression costs no predictor call and is fitted on the target itself, so it cannot disagree with the target
the way a smaller model does. `Surrogate` is the regression; `experiments/cascade_planner.py` uses it in place of
the draft model's scores.
"""

import numpy as np
import torch


def _features(x, full):
    cols = [np.ones((len(x), 1)), x]
    if full:
        i, j = np.triu_indices(x.shape[1])
        cols.append(x[:, i] * x[:, j])
    else:
        cols.append(x * x)
    return np.concatenate(cols, axis=1)


class Surrogate:
    """Quadratic ridge regression of a candidate's return on its action sequence, for one decision.

    add(plans, returns) records scored candidates; scores(plans) predicts the return of new ones, or None while
    fewer candidates have been scored than the smaller (diagonal) quadratic has parameters. With enough points the
    quadratic includes the cross terms. Inputs are standardised with the scored candidates' statistics."""

    def __init__(self, ridge=1e-2, margin=8):
        self.ridge, self.margin = ridge, margin
        self.x = self.y = None

    @staticmethod
    def actions(plans):
        """[n, rollout, 7] plans -> [n, rollout * 3] float64: the translation components, which are what vary."""
        return plans[:, :, :3].reshape(len(plans), -1).double().cpu().numpy()

    def add(self, plans, returns):
        x, y = self.actions(plans), torch.as_tensor(returns).double().cpu().numpy()
        self.x = x if self.x is None else np.concatenate([self.x, x])
        self.y = y if self.y is None else np.concatenate([self.y, y])

    def scores(self, plans):
        if self.y is None:
            return None
        n, d = self.x.shape
        if n < 1 + 2 * d + self.margin:
            return None
        full = n >= 1 + d + d * (d + 1) // 2 + self.margin
        mu, sd = self.x.mean(0), self.x.std(0) + 1e-9
        a = _features((self.x - mu) / sd, full)
        penalty = self.ridge * n * np.eye(a.shape[1])
        penalty[0, 0] = 0.0  # the intercept is not shrunk
        coef = np.linalg.solve(a.T @ a + penalty, a.T @ self.y)
        return torch.from_numpy(_features((self.actions(plans) - mu) / sd, full) @ coef)
