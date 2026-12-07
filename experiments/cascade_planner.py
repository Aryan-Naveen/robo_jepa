# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Candidate-level cascade in the RoboCasa planner (`run --cascade-draft 100m --rescore 16`).

Each CEM iteration samples the N candidates exactly as mpc_utils.cem does (same random draws, same order). A small
draft world model scores all of them; the target model (the run's --model-size) re-scores only the draft's top M,
and the elites are the target's best among those M. The mean/std update and the return values are those of
mpc_utils.cem, so with M >= N this is the stock planner. `--rescore-late M2 --late-from i` switches to M2 from CEM
iteration i on (the draft ranks converged candidates less reliably).

The draft needs its own KV-cached context. policy_client builds the target's context with batch-1 warm-up steps just
before calling CEM; those steps are recorded and replayed on the draft (`DraftContext`).

`run --running-cost` applies to the cascade too: both models score the goal distance after every rollout step
(experiments/planner_cem.py). So do mpc_utils.cem's options (Gaussian proposals, the stage-cost blend, executing
the best sampled plan): the draft scores with the same objective as the target, and the best plan is the target's
best among the candidates it re-scored in the final iteration.

`run --surrogate-draft` replaces the draft model by a regression fitted on the target's own scores of this decision
(experiments/surrogate_draft.py): no second model, no draft context.

Limits: one rank, and a single goal image (no intermediate goals), which is what `experiments run` uses.
"""

import torch

from .planner_cem import Scorer, check_supported, final_plan, init_mean_std, sample_candidates, select_and_update


class DraftContext:
    """Records the target's batch-1 warm-up steps (from a cache-free state up to the CEM call) and replays them."""

    def __init__(self):
        self.target = None
        self.records = []
        self.recording = False

    def patch_step(self, world_model_cls):
        step = world_model_cls.step
        ctx = self

        def recorded_step(model, action, state, *args, **kwargs):
            if model is ctx.target and state.features.shape[0] == 1:
                if state.cache is None:
                    ctx.records, ctx.recording = [], True
                if ctx.recording:
                    ctx.records.append((action.detach().clone(), state.features.detach().clone(),
                                        None if state.states is None else state.states.detach().clone()))
            return step(model, action, state, *args, **kwargs)

        world_model_cls.step = recorded_step

    def build(self, draft, wm_state, device="cuda"):
        """The draft's version of wm_state (the target's batch-1 context given to CEM)."""
        self.recording = False
        if wm_state.cache is None:  # no warm-up yet: the state is just features, valid for any model
            return wm_state
        if not self.records:
            raise RuntimeError("cascade: CEM got a KV-cached context but no warm-up steps were recorded")
        return _replay(draft, self.records, wm_state.features, wm_state.states, wm_state.view_map,
                       wm_state.embodiment_ids, device)

    def snapshot(self, wm_state):
        """CPU copies of what this decision started from (`run --save-contexts`): the warm-up steps and the context
        frame given to CEM. `restore` rebuilds the state for any model."""
        self.recording = False
        warmup = [] if wm_state.cache is None else [
            {"action": _cpu(action), "features": _cpu(features), "states": _cpu(states)}
            for action, features, states in self.records]
        return {"warmup": warmup, "features": _cpu(wm_state.features), "states": _cpu(wm_state.states),
                "view_map": _cpu(wm_state.view_map), "embodiment_ids": _cpu(wm_state.embodiment_ids)}

    @staticmethod
    def restore(model, snapshot, device="cuda"):
        """`model`'s batch-1 state for a saved context: cache-free if the decision had no warm-up, else replayed."""
        from app.robo_jepa.world_model import WorldModelState
        if not snapshot["warmup"]:
            return WorldModelState.from_features(features=snapshot["features"], states=snapshot["states"],
                                                 view_map=snapshot["view_map"],
                                                 embodiment_ids=snapshot["embodiment_ids"]).to(device)
        records = [(w["action"], w["features"], w["states"]) for w in snapshot["warmup"]]
        return _replay(model, records, snapshot["features"], snapshot["states"], snapshot["view_map"],
                       snapshot["embodiment_ids"], device)


def _cpu(value):
    return value.detach().to("cpu", copy=True) if torch.is_tensor(value) else value


def _replay(model, records, features, states, view_map, embodiment_ids, device):
    """Run the recorded batch-1 warm-up steps on `model` and hand it the context frame the target was given."""
    from app.robo_jepa.world_model import WorldModelState
    _, feats0, states0 = records[0]
    st = WorldModelState.from_features(features=feats0, states=states0, view_map=view_map,
                                       embodiment_ids=embodiment_ids).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i, (action, _, _) in enumerate(records):
            _, st = model.step(action, st, no_grad=True, device=device, use_cache=True, batch=100)
            nxt = records[i + 1] if i + 1 < len(records) else (None, features, states)
            st.features = nxt[1].to(device)
            if nxt[2] is not None:
                st.states = nxt[2].to(device)
    return st


def cascade_cem(world_model, wm_state, goal_features, *, draft, draft_state, rescore, rescore_late=None,
                late_from=None, running_cost=False, surrogate=False,
                rollout=3, cem_steps=5, action_dim=7, action_repeat=1, momentum_mean=0.0, momentum_std=0.25,
                momentum_mean_gripper=0.0, momentum_std_gripper=0.25, samples=100, cutoff=0.95, use_gripper=False,
                maxnorm=0.05, view_weights=None, robot_init_std=0.05, gripper_init_std=0.10, maxgripper=0.10,
                objective=None, translation_only=True, num_batches=1, prev_actions=None, world_size=1,
                device="cuda", use_cache=True, global_step=0, total_steps=100, stats=None,
                proposal_distribution="legacy", final_selection="mean", stage_cost_weight=0.0, **_unused):
    """mpc_utils.cem (single rank, single goal image) with the draft/target cascade. Returns (rewards, means, stds)."""
    check_supported(world_size, goal_features)
    if running_cost and stage_cost_weight:
        raise ValueError("cascade: choose the running cost or the stage-cost blend, not both")
    rollout = min(rollout, total_steps - global_step)
    mean, std = init_mean_std(rollout, action_dim, prev_actions, robot_init_std, gripper_init_std, translation_only)
    n = num_batches * samples
    cutoff_n = int(cutoff) if cutoff > 1 else max(int(n * (1 - cutoff)), 3)
    target_scorer = Scorer(world_model, wm_state, goal_features, objective, samples, action_repeat, device, use_cache,
                           running_cost, stage_cost_weight)
    if surrogate:
        from .surrogate_draft import Surrogate
        fitted = Surrogate()
    else:
        draft_scorer = Scorer(draft, draft_state, goal_features, objective, samples, action_repeat, device, use_cache,
                              running_cost, stage_cost_weight)
    mean_list, std_list, rewards = [], [], []
    for step in range(cem_steps):
        m = rescore_late if (rescore_late is not None and late_from is not None and step >= late_from) else rescore
        plans = sample_candidates(mean, std, rollout, samples, num_batches, translation_only, maxnorm, use_gripper,
                                  maxgripper, proposal_distribution)
        guess = None
        if m >= n:
            idx = torch.arange(n)
        elif surrogate:
            guess = fitted.scores(plans)  # None until enough candidates of this decision have been scored
            idx = torch.arange(m) if guess is None else guess.topk(m).indices
        else:
            d = draft_scorer(plans).sum(1)  # [n, V] returns under the draft
            w = view_weights or [1.0 / d.shape[1]] * d.shape[1]
            idx = (d * torch.tensor(w)).sum(1).topk(m).indices
        kept, scored = plans[idx], target_scorer(plans[idx])
        agreement = None
        if surrogate:
            w = view_weights or [1.0 / scored.shape[2]] * scored.shape[2]
            truth = (scored.sum(1) * torch.tensor(w)).sum(1)
            if guess is not None:  # how the regression ranked the candidates it chose, against the target's scores
                ranks = torch.stack([guess[idx].argsort().argsort().double(), truth.argsort().argsort().double()])
                agreement = float(torch.corrcoef(ranks)[0, 1])
            fitted.add(kept, truth)
        mean, std, elite_returns = select_and_update(kept, scored, mean, std, cutoff_n,
                                                     view_weights, momentum_mean, momentum_std,
                                                     momentum_mean_gripper, momentum_std_gripper)
        mean_list.append(mean.clone())
        std_list.append(std.clone())
        rewards.append(elite_returns)
        if stats is not None:
            stats.append({"global_step": global_step, "iter": step, "rescored": len(idx),
                          "chosen_by": "all" if m >= n else "draft" if not surrogate else
                          "order" if guess is None else "surrogate", "surrogate_spearman_among_chosen": agreement})
    mean_list[-1] = final_plan(mean_list[-1], kept, scored, view_weights, final_selection)
    return rewards, mean_list, std_list
