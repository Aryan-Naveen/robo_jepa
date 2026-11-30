# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Two-model CEM for the planner: `python -m experiments run --spec <mode> --draft-size <size>`.

The stock planner (app/robo_jepa/mpc/mpc_utils.py `cem`) rolls every candidate out with one predictor. Here a small
draft predictor shares the work with the run's `--model-size` predictor (the target). Both read and write the same
latents, so they score the same candidates against the same goal.

Modes (`EXPERIMENT_SPEC`):
  * `cascade`: candidate-level speculation. Each CEM iteration the draft rolls out all N candidates, the target
    re-scores only the draft's best `--spec-top-m`, and the elites are the target's best among those. The target
    does M / N of its usual work.
  * `draft_then_target`: the draft alone for the early iterations, the target alone for the last
    `--spec-target-iters`; or, with `--spec-draft-iters`, the draft alone for that many first iterations of every
    decision and the target for the rest.
  * `draft`: the draft alone (the cheap end of the trade-off).
  * `target`: the target alone, through this file's CEM loop. It must reproduce the stock planner.
  * `shadow`: the target plans alone, as in `target`, and the draft scores the same candidates on the side. Each
    CEM iteration logs how the two rankings agree (Spearman, share of the target's elites in the draft's top M).
  * `check`: runs the stock `cem` and this loop in `target` mode from the same random state at every decision,
    logs the largest difference between their plans, and returns the stock result.

The loop mirrors `mpc_utils.cem` for the runner's settings (one process, one goal image): candidates are drawn in
the same random-number order, elites are refit with the same momentum rule. `instrument.py` keeps timing each
decision around it; the target's forwards stay under its "predictor" recorder, and the draft's time and the number
of candidates each model scored go to `<trial>/spec.json`.
"""

import contextlib
import gc
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

MODES = ("target", "draft", "cascade", "draft_then_target", "shadow", "check")


def sample_actions(samples, rollout, mean, std, maxnorm, translation_only, use_gripper, maxgripper):
    """One batch of candidate action sequences [samples, rollout, 7], drawn exactly as mpc_utils.cem draws them
    (same calls in the same order, so the two consume the random stream identically)."""
    steps = []
    for h in range(rollout):
        r = np.random.uniform(size=samples)
        th1 = np.random.uniform(size=samples) * 2 * np.pi
        th2 = np.random.uniform(size=samples) * 2 * np.pi
        x = r * np.cos(th1) * np.cos(th2)
        y = r * np.cos(th1) * np.sin(th2)
        z = r * np.sin(th1)
        action_samples = torch.from_numpy(np.stack([x, y, z], axis=1)).float()
        rotation_samples = torch.from_numpy(np.random.normal(size=(samples, 3))).float()
        action_samples = torch.cat([action_samples, rotation_samples], dim=1)
        action_samples = action_samples * std[h][:6] + mean[h][:6]
        if translation_only:
            action_samples[:, 3:6] = 0.0
        norms = action_samples[:, :3].norm(p=2, dim=1, keepdim=True)
        action_samples[:, :3] = torch.where(norms < maxnorm, action_samples[:, :3],
                                            action_samples[:, :3] / norms * maxnorm)
        if use_gripper:
            gripper = torch.randn((samples, 1)) * std[h][6:] + mean[h][6:]
            gripper.clip_(min=-maxgripper, max=maxgripper)
        else:
            gripper = torch.zeros((samples, 1))
        steps.append(torch.cat([action_samples, gripper], dim=1)[:, None])
    return torch.cat(steps, dim=1)


def roll(step, base, actions, action_repeat, device, use_cache):
    """Roll one batch of action sequences out from `base` and return the last predictor output [k, 1, V, H, W, C].
    `base` should be a fresh `state.repeat(k)` that nothing else references: mpc_utils.cem keeps its repeated state
    alive across batches, which holds two copies of the KV cache once it wraps (12 GB for the 1B predictor at
    batch 16). The values are the same either way."""
    history, out = base.to(device), None
    del base
    for h in range(actions.shape[1]):
        new_action = actions[:, h:h + 1]
        for _ in range(action_repeat):
            out, history = step(new_action / action_repeat, history, no_grad=True, device=device, use_cache=use_cache,
                                batch=100)
    return out


def agreement(draft, target, elites, tops=(4, 8, 16, 32)):
    """How the draft's ranking of one CEM population compares with the target's. Scores [n], higher is better.
    recall@M: share of the target's `elites` best candidates that are among the draft's best M."""
    best, order = target.topk(elites).indices, draft.argsort(descending=True)
    rd, rt = (x.argsort().argsort().float() - (len(x) - 1) / 2 for x in (draft, target))
    out = {"spearman": float((rd * rt).sum() / (rd.norm() * rt.norm() + 1e-12)), "same_best": bool(order[0] == best[0])}
    out.update({f"recall@{m}": float(torch.isin(best, order[:m]).float().mean()) for m in tops if m <= len(draft)})
    return out


def refit(mean, std, actions, reward_batches, verified, p):
    """Elite selection and the momentum update of mpc_utils.cem. `verified` marks the candidates whose reward may
    be used (all of them, except in a cascade). Returns the new mean and std and the elites' mean per-view return."""
    returns = reward_batches.sum(1)
    sims = returns.clone()
    cutoff_n = int(p["cutoff"]) if p["cutoff"] > 1 else max(int(len(actions) * (1 - p["cutoff"])), 3)
    weights = p["view_weights"] or [1.0 / returns.shape[1]] * returns.shape[1]
    for j, w in enumerate(weights):
        returns[:, j] *= w
    score = returns.sum(1)
    score[~verified] = -float("inf")
    top = score.topk(cutoff_n, largest=True)
    selected = actions[top.indices]
    new_mean, new_std = selected.mean(0), selected.std(0)
    reward_mask = (reward_batches.sum(2) != 0).any(0).flip(0).long().cumsum(0).flip(0).bool()
    mean_update = torch.cat([new_mean[:, :6] * (1 - p["momentum_mean"]) + mean[:, :6] * p["momentum_mean"],
                             new_mean[:, 6:] * (1 - p["momentum_mean_gripper"]) + mean[:, 6:] * p["momentum_mean_gripper"]],
                            dim=1)
    std_update = torch.cat([new_std[:, :6] * (1 - p["momentum_std"]) + std[:, :6] * p["momentum_std"],
                            new_std[:, 6:] * (1 - p["momentum_std_gripper"]) + std[:, 6:] * p["momentum_std_gripper"]],
                           dim=1)
    mean = torch.where(reward_mask.unsqueeze(1), mean_update, mean)
    std = torch.where(reward_mask.unsqueeze(1), std_update, std)
    return mean, std, sims[top.indices].mean(0)


class SpecPlanner:
    def __init__(self, mode, trial, stock_cem, loader):
        if mode not in MODES:
            raise ValueError(f"EXPERIMENT_SPEC={mode!r}: use one of {MODES}")
        self.mode, self.trial, self.stock_cem, self.loader = mode, Path(trial), stock_cem, loader
        self.signature = inspect.signature(stock_cem)
        self.top_m = int(os.environ.get("EXPERIMENT_SPEC_TOP_M") or 16)
        self.target_iters = int(os.environ.get("EXPERIMENT_SPEC_TARGET_ITERS") or 3)
        # draft_then_target: when set, the draft runs the first `draft_iters` CEM iterations of every decision
        # (where the population is broad) and the target all later ones, whatever the number of iterations
        self.draft_iters = int(os.environ.get("EXPERIMENT_SPEC_DRAFT_ITERS") or 0)
        # Candidates per target forward. The default is the planner's batch; a smaller chunk scores the same
        # candidates in more, smaller forwards (same samples, same order), for GPUs the full batch does not fit.
        self.chunk = int(os.environ.get("EXPERIMENT_SPEC_CHUNK") or 0)
        self.draft = None
        self.draft_name = os.environ.get("EXPERIMENT_SPEC_DRAFT_NAME") or "draft"
        # shadow: further drafts whose rankings of the same candidates are logged, {name: [directory, weights]} or
        # {name: [directory, weights, {"quant": ..., "smooth_alpha": ..., "calib_stats": ..., "sage": bool}]}
        self.extra_spec = json.loads(os.environ.get("EXPERIMENT_SPEC_SHADOW_DRAFTS") or "{}")
        self.extra = {}
        self.sage = set()  # the further drafts that run with 8-bit attention
        self.prev = None  # the previous decision's newest real frame and pose: the draft's cache is warmed from it
        self.decisions = []
        self.stats = None

    # -- draft model ------------------------------------------------------------------------------------------

    def load_draft(self, device, target=None, directory=None, weights=None, variant=None):
        directory = directory or os.environ["EXPERIMENT_SPEC_DRAFT_DIR"]
        wm = self.loader(directory, load_encoder=False, load_decoder=False, device=device,
                         weights_filename=weights or os.environ["EXPERIMENT_SPEC_DRAFT_WEIGHTS"])
        wm.transition_model.eval()
        wm.transition_model.requires_grad_(False)
        wm.transition_model.to(device)
        tm, ref = wm.transition_model, getattr(target, "transition_model", None)
        if ref is not None and tm.attn_mask_cache.keys() == ref.attn_mask_cache.keys():
            # both predictors pre-build the same attention masks on the GPU (about 0.5 GB); keep one copy
            tm.attn_mask_cache, tm.attn_mask = ref.attn_mask_cache, ref.attn_mask
        print(f"[experiments] spec: draft predictor loaded from {directory} "
              f"({sum(p.numel() for p in wm.transition_model.parameters()) / 1e6:.0f}M parameters)", flush=True)
        if variant:  # the same call instrument.py makes for a --quant run
            from .quant import apply_variant
            info = apply_variant(tm, variant["quant"], variant.get("smooth_alpha"), variant.get("calib_stats"))
            print(f"[experiments] spec: draft variant {variant['quant']}: {info['quantized_linears']} linear layers "
                  f"replaced", flush=True)
        return wm

    @contextlib.contextmanager
    def attention(self, name):
        """SageAttention replaces the predictor's attention function for the whole process, so for a further
        draft that uses it the patch is set around that draft's forwards only."""
        if name not in self.sage:
            yield
            return
        from . import sage_attn
        sage_attn.apply()
        try:
            yield
        finally:
            sage_attn.remove()

    def shadow_state(self, model, wm_state, device):
        """The state `model` would be in at this decision: policy_client.py warms the target's KV cache with the
        previous real frame and the pose difference between the two frames (state-delta embodiment), then feeds the
        newest frame. The same is done here for another model from the frame and pose remembered at the previous
        decision."""
        from app.robo_jepa.embodiment_preprocessing import resolve_embodiment_name
        from app.robo_jepa.world_model import STATE_DELTA_EMBODIMENTS, WorldModelState
        feats, states = wm_state.features, wm_state.states
        meta = dict(view_map=wm_state.view_map, embodiment_ids=wm_state.embodiment_ids)
        if wm_state.cache is None:  # first decision of an episode: one frame, nothing cached
            return WorldModelState.from_features(features=feats, states=states, **meta)
        name = resolve_embodiment_name(wm_state.embodiment_ids, getattr(model.model, "embodiment_list", None))
        if name not in STATE_DELTA_EMBODIMENTS or self.prev is None or states is None:
            raise NotImplementedError(f"spec planner: cannot rebuild the context for embodiment {name!r}")
        prev_feats, prev_states = self.prev
        st = WorldModelState.from_features(features=prev_feats, states=prev_states, **meta).to(device)
        action = states.detach().cpu() - prev_states  # state-delta: the action is the pose difference
        with torch.no_grad():
            _, st = model.step(action, st, no_grad=True, device=device, use_cache=True, batch=100)
        st.features, st.states = feats.to(device), states.to(device)
        return st

    # -- CEM --------------------------------------------------------------------------------------------------

    def timed(self, key, fn):
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        self.stats[key] += time.perf_counter() - t
        return out

    def loop(self, mode, p):
        """mpc_utils.cem with a choice of which predictor scores which candidates."""
        if isinstance(p["goal_features"], dict) or p["world_size"] != 1:
            raise NotImplementedError("spec planner: one process and a single goal image only")
        wm, wm_state, device, samples = p["world_model"], p["wm_state"], p["device"], p["samples"]
        step_func = p["step_func"] or wm.step
        rollout = min(p["rollout"], p["total_steps"] - p["global_step"])
        action_dim = p["action_dim"]
        if p["prev_actions"] is None:
            mean = torch.zeros((rollout, action_dim))
        else:
            mean = p["prev_actions"]
            if len(mean) < rollout:
                mean = torch.cat([mean, torch.zeros((rollout - len(mean), action_dim))])
        std = torch.cat([torch.ones((rollout, action_dim - 1)) * p["robot_init_std"],
                         torch.ones((rollout, 1)) * p["gripper_init_std"]], dim=1)
        if p["translation_only"]:
            std[:, 3:6] = 0.0
        views = wm_state.features.shape[2]
        n = samples * p["num_batches"]
        draft_base = None
        extra_bases = {}
        if mode != "target":
            draft_base = self.timed("draft_warm_s", lambda: self.shadow_state(self.draft, wm_state, device))
        if mode == "shadow":
            for k, m in self.extra.items():
                with self.attention(k):
                    extra_bases[k] = self.timed("draft_warm_s", lambda: self.shadow_state(m, wm_state, device))
        goal = p["goal_features"].flatten(3, 5)

        def score(step, base, actions):
            out = roll(step, base, actions, p["action_repeat"], device, p["use_cache"])
            return p["objective"](goal, out.flatten(3, 5).to(device)).cpu()[:, 0]  # [k, V]

        def score_target(actions):
            """Target rewards [len(actions), V], in chunks. A chunk that does not fit is halved for the rest of
            the episode and retried; each candidate's rollout does not depend on the others in its chunk."""
            out, i = [], 0
            while i < len(actions):
                k = min(self.chunk or samples, len(actions) - i)
                try:
                    out.append(score(step_func, wm_state.repeat(k), actions[i:i + k]))
                    i += k
                    continue
                except torch.OutOfMemoryError:
                    if k == 1:
                        raise
                # outside the handler, so the failed forward's frames no longer hold its tensors
                self.chunk = max(1, k // 2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[experiments] spec: target chunk of {k} did not fit, continuing with {self.chunk}", flush=True)
            return torch.cat(out)

        rewards, mean_list, std_list = [], [], []
        for it in range(p["cem_steps"]):
            actions = torch.cat([sample_actions(samples, rollout, mean, std, p["maxnorm"], p["translation_only"],
                                                p["use_gripper"], p["maxgripper"]) for _ in range(p["num_batches"])])
            it_mode = mode
            if mode == "draft_then_target":
                if self.draft_iters:
                    it_mode = "draft" if it < self.draft_iters else "target"
                else:
                    it_mode = "target" if it >= p["cem_steps"] - self.target_iters else "draft"
            reward_batches = torch.zeros((n, rollout, views))
            verified = torch.ones(n, dtype=torch.bool)
            last = rollout - 1
            def score_draft(model, base, batch=samples):
                return self.timed("draft_s", lambda: torch.cat([
                    score(model.step, base.repeat(len(actions[i:i + batch])), actions[i:i + batch])
                    for i in range(0, n, batch)]))

            if it_mode in ("draft", "cascade", "shadow"):
                draft_rewards = score_draft(self.draft, draft_base)
                self.stats["draft_candidates"] += n
                if it_mode != "shadow":
                    reward_batches[:, last] = draft_rewards
            if it_mode in ("target", "shadow"):
                reward_batches[:, last] = self.timed("target_s", lambda: score_target(actions))
                self.stats["target_candidates"] += n
                if it_mode == "shadow":  # the target plans alone; the draft's scores are only compared with its
                    w = torch.tensor(p["view_weights"] or [1.0 / views] * views)
                    elites = int(p["cutoff"]) if p["cutoff"] > 1 else max(int(n * (1 - p["cutoff"])), 3)
                    scores = {self.draft_name: draft_rewards}
                    for k in list(self.extra):  # a further draft that does not fit is dropped, the episode goes on
                        before = self.stats["draft_s"]
                        try:
                            with self.attention(k):  # in the target's chunks, so their times compare
                                scores[k] = score_draft(self.extra[k], extra_bases[k], self.chunk or samples)
                            times = self.stats.setdefault("extra_s", {})
                            times[k] = times.get(k, 0.0) + self.stats["draft_s"] - before
                            continue
                        except torch.OutOfMemoryError:
                            pass
                        del self.extra[k], extra_bases[k]
                        gc.collect()
                        torch.cuda.empty_cache()
                        print(f"[experiments] spec: shadow draft {k} did not fit and is no longer logged", flush=True)
                    for name, r in scores.items():
                        self.stats.setdefault("shadow", []).append({
                            "iteration": it, "std_xyz": float(std[:, :3].mean()), "draft": name,
                            **agreement((r * w).sum(1), (reward_batches[:, last] * w).sum(1), elites)})
            elif it_mode == "cascade":
                weights = p["view_weights"] or [1.0 / views] * views
                keep = (draft_rewards * torch.tensor(weights)).sum(1).topk(min(self.top_m, n)).indices

                def rescore():
                    out = torch.zeros((n, views))
                    out[keep] = score_target(actions[keep])
                    return out
                target_rewards = self.timed("target_s", rescore)
                self.stats["target_candidates"] += len(keep)
                reward_batches = torch.zeros((n, rollout, views))
                reward_batches[:, last] = target_rewards
                verified = torch.zeros(n, dtype=torch.bool)
                verified[keep] = True
            mean, std, elite_return = refit(mean, std, actions, reward_batches, verified, p)
            mean_list.append(mean.clone())
            std_list.append(std.clone())
            rewards.append(elite_return)
        return rewards, mean_list, std_list

    def cem(self, *args, **kwargs):
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        p = dict(bound.arguments)
        wm_state, device = p["wm_state"], p["device"]
        self.stats = {"decision": len(self.decisions) + 1, "global_step": p["global_step"], "mode": self.mode,
                      "draft_s": 0.0, "target_s": 0.0, "draft_warm_s": 0.0, "draft_candidates": 0,
                      "target_candidates": 0}
        if self.draft is None and self.mode not in ("target", "check"):
            self.draft = self.load_draft(device, p["world_model"])
            if self.mode == "shadow":
                self.extra = {k: self.load_draft(device, p["world_model"], *v) for k, v in self.extra_spec.items()}
                self.sage = {k for k, v in self.extra_spec.items() if len(v) > 2 and v[2].get("sage")}
        if self.mode == "check":
            np_state, torch_state = np.random.get_state(), torch.get_rng_state()
            result = self.stock_cem(*args, **kwargs)
            after = np.random.get_state()[1].copy()
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            mine = self.loop("target", p)
            self.stats["check_mean_max_abs_diff"] = max(float((a - b).abs().max()) for a, b in zip(result[1], mine[1]))
            self.stats["check_std_max_abs_diff"] = max(float((a - b).abs().max()) for a, b in zip(result[2], mine[2]))
            self.stats["check_same_random_stream"] = bool((np.random.get_state()[1] == after).all())
            if wm_state.cache is not None and self.prev is not None:  # the rebuilt context must match the planner's
                shadow = self.shadow_state(p["world_model"], wm_state, device)
                k = wm_state.cache.pointer[0]
                self.stats["check_context_max_abs_diff"] = max(
                    float((a[:, :, :k].float() - b[:, :, :k].float()).abs().max())
                    for a, b in zip(wm_state.cache.keys + wm_state.cache.values, shadow.cache.keys + shadow.cache.values))
                self.stats["check_context_scale"] = float(wm_state.cache.keys[0][:, :, :k].float().abs().mean())
            print(f"[experiments] spec check: {json.dumps(self.stats)}", flush=True)
        else:
            result = self.loop(self.mode, p)
        self.prev = (wm_state.features.detach().cpu().clone(),
                     None if wm_state.states is None else wm_state.states.detach().cpu().clone())
        self.decisions.append(self.stats)
        tmp = self.trial / "spec.json.tmp"
        tmp.write_text(json.dumps({"mode": self.mode, "top_m": self.top_m, "target_iters": self.target_iters,
                                   "draft_iters": self.draft_iters,
                                   "draft_dir": os.environ.get("EXPERIMENT_SPEC_DRAFT_DIR"),
                                   "decisions": self.decisions}, indent=2))
        tmp.replace(self.trial / "spec.json")
        return result


def apply(trial):
    """Install the two-model CEM. Call before instrument.py wraps `mpc_utils.cem` and
    `WorldModel.load_pretrained`, so that its timing wraps this loop and the draft loads through the stock loader."""
    mode = os.environ.get("EXPERIMENT_SPEC", "")
    if not mode or mode == "none":
        return None
    from app.robo_jepa.mpc import mpc_utils
    from app.robo_jepa.world_model import WorldModel
    planner = SpecPlanner(mode, trial, mpc_utils.cem, WorldModel.load_pretrained)
    mpc_utils.cem = planner.cem
    print(f"[experiments] spec planner: mode {mode}, top M {planner.top_m}, target iterations {planner.target_iters}",
          flush=True)
    return planner
