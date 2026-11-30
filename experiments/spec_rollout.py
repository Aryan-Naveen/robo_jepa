# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Rollout building blocks for speculative decoding with two predictors (a small draft, a large target).

All released predictor sizes read and write the same latent space (same frozen encoder, 1664-d layer-normed
features, same tokens per frame), so a frame predicted by one model can be fed to another.

  * `warm_state`: a planner-style state, one real frame in the KV cache and the next as input.
  * `ar_rollout`: the KV-cached autoregressive rollout the planner runs (experiments/fast_planner.py step).
  * `teacher_forced`: one uncached frame-causal forward of a model over frames produced elsewhere. This is the
    verify pass: by causality its output at each position is that model's next-frame prediction given the frames
    before it. It processes the cached context frame again, because the predictor cannot append several frames to a
    non-empty KV cache.
  * `speculative_rollout`: draft K frames, verify them in one pass, keep the longest prefix within tolerance,
    replace the first rejected frame by the target's prediction, repeat.
"""

import time

import torch

AUTOCAST = dict(device_type="cuda", dtype=torch.float16)


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def warm_state(wm, f0, f1, p0, p1, warm_action, view_map, embodiment_ids):
    """Batch-1 state for a rollout that starts from real frames f0, f1 ([1, 1, V, H, W, C]) with poses p0, p1: f0
    goes through the KV cache with the action that led to f1, as scripts/deployment/.../policy_client.py warms it.
    Call `.repeat(k)` on it for each batch of k candidates and hand that copy to `ar_rollout`."""
    from app.robo_jepa.world_model import WorldModelState
    st = WorldModelState.from_features(features=f0, states=p0, view_map=view_map, embodiment_ids=embodiment_ids)
    st = st.to("cuda")
    with torch.no_grad(), torch.amp.autocast(**AUTOCAST):
        _, st = wm.step(warm_action, st, no_grad=True, device="cuda", use_cache=True)
    st.features, st.states = f1.to("cuda"), p1.to("cuda")
    return st


@torch.no_grad()
def ar_rollout(wm, state, actions):
    """KV-cached rollout of `actions` ([B, H, A]) from `state`.

    Returns the predicted frames [B, H, V, h, w, C], the pose fed with each input frame [B, H, S] (the planner
    integrates poses from the actions, independently of the model), the synchronized seconds spent, and the
    final state (its next input is the last predicted frame)."""
    hist, frames, poses = state.to("cuda"), [], []
    del state  # if the caller keeps no reference either, the KV cache is not duplicated when it wraps
    t = sync_time()
    with torch.amp.autocast(**AUTOCAST):
        for h in range(actions.shape[1]):
            poses.append(hist.states)
            _, hist = wm.step(actions[:, h:h + 1], hist, no_grad=True, device="cuda", use_cache=True)
            frames.append(hist.features)
    seconds = sync_time() - t
    return torch.cat(frames, dim=1), torch.cat(poses, dim=1), seconds, hist


def model_dims(wm, x, kind):
    """Pad or convert actions / poses to the model's width, as the planner step does."""
    from app.robo_jepa.embodiment_preprocessing import get_action_preprocessor, get_state_preprocessor
    dim = wm.model.action_dim if kind == "action" else wm.model.state_dim
    if x.shape[-1] == dim:
        return x
    return (get_action_preprocessor(None) if kind == "action" else get_state_preprocessor(None))(x, dim)


@torch.no_grad()
def teacher_forced(wm, f0, p0, warm_action, inputs, poses, actions, view_map, embodiment_ids):
    """One uncached frame-causal forward over [f0, inputs...].

    `inputs` [B, K, ...] are the frames fed at rollout steps 1..K (the newest real frame, then drafted frames),
    `poses` [B, K, S] the poses fed with them and `actions` [B, K, A] the actions applied to them. Returns the
    model's predictions for steps 1..K [B, K, ...] and the synchronized seconds spent."""
    b = inputs.shape[0]
    feats = torch.cat([f0.to(inputs).expand(b, -1, -1, -1, -1, -1), inputs], dim=1)
    acts = torch.cat([model_dims(wm, warm_action, "action").to(actions.device).expand(b, -1, -1),
                      model_dims(wm, actions, "action")], dim=1)
    states = torch.cat([model_dims(wm, p0, "state").to(poses.device).expand(b, -1, -1),
                        model_dims(wm, poses, "state")], dim=1)
    t = sync_time()
    with torch.amp.autocast(**AUTOCAST):
        out, _, _, _ = wm.forward(feats, acts, states=states, camera_extrinsics=None, view_map=view_map,
                                  embodiment_ids=embodiment_ids, dt=None, use_cache=False, cache=None)
    seconds = sync_time() - t
    return out[:, 1:], seconds


def halving(fn, batch_size, chunk=None):
    """Run fn(slice) over a batch, halving the chunk on a CUDA out-of-memory error (start from `chunk` if given).
    Returns the list of results and the chunk size that fitted."""
    chunk = min(chunk or batch_size, batch_size)
    while True:
        try:
            return [fn(slice(i, min(i + chunk, batch_size))) for i in range(0, batch_size, chunk)], chunk
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)


def rel_l1(a, b):
    """Normalized L1 error of frames a against reference frames b, per sample and step:
    ||a - b||_1 / ||b||_1 over views and tokens ([B, K, ...] -> [B, K]). Equation 2 of the proposal."""
    a, b = a.float(), b.float()
    return (a - b).abs().flatten(2).sum(-1) / (b.abs().flatten(2).sum(-1) + 1e-8)


def goal_cost(frames, goal, view_weights=None):
    """The planner's objective with the sign flipped (lower is better): mean absolute difference between a
    predicted frame and the goal frame per view (mpc_utils.l1), then the view-weighted sum.
    frames [B, V, h, w, C], goal [1, V, h, w, C] -> ([B], per-view [B, V])."""
    per_view = (frames.float() - goal.float()).abs().flatten(2).mean(-1)
    w = torch.full((per_view.shape[1],), 1.0 / per_view.shape[1]) if view_weights is None else torch.tensor(view_weights)
    return (per_view * w.to(per_view)).sum(-1), per_view


@torch.no_grad()
def prime_state(wm, ctx, frames, poses, actions):
    """State of `wm` after the real context and the given frames for steps 1..m ([B, m, ...], m >= 0): every frame
    but the newest goes into a fresh KV cache in one frame-causal forward, and the newest is the next input.
    `poses` [B, H, S] are the poses fed at steps 1..H and `actions` [B, H, A] the rollout actions."""
    from app.robo_jepa.world_model import WorldModelState
    b, m = actions.shape[0], frames.shape[1]
    f0 = ctx["f0"].to("cuda").expand(b, -1, -1, -1, -1, -1)
    f1 = ctx["f1"].to("cuda").expand(b, -1, -1, -1, -1, -1)
    seq = torch.cat([f0, f1, frames.to(f0.dtype)], dim=1)
    acts = torch.cat([model_dims(wm, ctx["warm_action"], "action").to("cuda").expand(b, -1, -1),
                      model_dims(wm, actions[:, :m], "action")], dim=1)
    states = torch.cat([model_dims(wm, ctx["p0"], "state").to("cuda").expand(b, -1, -1),
                        model_dims(wm, poses[:, :m], "state")], dim=1)
    view_map = ctx["view_map"].to("cuda").expand(b, -1)
    emb = ctx["embodiment_ids"].to("cuda").expand(b, -1)
    with torch.amp.autocast(**AUTOCAST):
        _, _, _, cache = wm.forward(seq[:, :-1], acts, states=states, camera_extrinsics=None, view_map=view_map,
                                    embodiment_ids=emb, dt=None, use_cache=True, cache=None, cache_size=0,
                                    input_position=0)
    return WorldModelState(actions=acts[:, :0], features=seq[:, -1:], cache=cache, feature_positions=m + 1,
                           states=model_dims(wm, poses[:, m:m + 1], "state"), view_map=view_map, embodiment_ids=emb)


@torch.no_grad()
def speculative_rollout(draft, target, ctx, actions, poses, k, tau):
    """Frame-level draft-verify rollout of `actions` [B, H, A]; `poses` [B, H, S] are the poses fed at each step.

    Each round the draft proposes up to `k` frames from the current position and the target scores them in one
    teacher-forced pass. The batch advances together: it keeps the longest prefix whose error (rel_l1 against the
    target's output) is within `tau` for every sample. The first rejected position takes the target's prediction,
    which is the target's exact next frame given the frames kept so far. With tau < 0 nothing is ever accepted and
    the result is the target's own rollout, one frame per round.

    The draft's KV cache cannot be rolled back, so after a rejection it is rebuilt from the kept frames
    (`prime_state`); after a fully accepted round the draft continues from its own state.
    `ctx` holds f0, f1, p0, warm_action, view_map, embodiment_ids for one sample ([1, ...]).

    Returns the frames [B, H, ...] and a log: rounds, drafted and accepted frame counts, the accepted prefix of
    each sample per round, and draft / verify / rebuild seconds."""
    b, horizon = actions.shape[:2]
    kept = torch.zeros((b, 0) + tuple(ctx["f1"].shape[2:]), device="cuda", dtype=torch.float16)
    f1 = ctx["f1"].to("cuda").expand(b, -1, -1, -1, -1, -1)
    view_map = ctx["view_map"].to("cuda").expand(b, -1)
    emb = ctx["embodiment_ids"].to("cuda").expand(b, -1)
    log = {"rounds": 0, "drafted": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0, "rebuild_s": 0.0,
           "sample_accept": []}
    state = None
    while kept.shape[1] < horizon:
        done = kept.shape[1]
        n = min(k, horizon - done)
        if state is None:
            t = sync_time()
            state = prime_state(draft, ctx, kept, poses, actions)
            log["rebuild_s"] += sync_time() - t
        drafted, _, s, state = ar_rollout(draft, state, actions[:, done:done + n])
        drafted = drafted.to(torch.float16)
        log["draft_s"] += s
        inputs = torch.cat([f1.to(torch.float16), kept, drafted[:, :n - 1]], dim=1)
        verified, s = teacher_forced(target, ctx["f0"].to("cuda"), ctx["p0"].to("cuda"), ctx["warm_action"].to("cuda"),
                                     inputs, poses[:, :done + n], actions[:, :done + n], view_map, emb)
        log["verify_s"] += s
        verified = verified[:, done:].to(torch.float16)  # the target's predictions for the n drafted positions
        ok = rel_l1(drafted, verified) <= tau  # [B, n]
        log["sample_accept"].append(ok.float().cumprod(1).sum(1).cpu())
        prefix = int(ok.all(0).float().cumprod(0).sum().item())  # accepted by every sample in the batch
        log["rounds"] += 1
        log["drafted"] += n
        log["accepted"] += prefix
        if prefix < n:
            kept = torch.cat([kept, drafted[:, :prefix], verified[:, prefix:prefix + 1]], dim=1)
            state = None  # the draft's cache now holds frames that were thrown away
        else:
            kept = torch.cat([kept, drafted], dim=1)
    return kept, log
