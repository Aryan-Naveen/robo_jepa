# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Draft-and-verify with a small draft world model, without the simulator (`python -m experiments cascade`).

Runs on DROID holdout clips (encoded features, cached as for `bench --holdout`). Each clip is a planning problem:
the first `--ctx-frames` real frames are the context, the real frame `--horizon` steps later is the goal, and the
clip's own actions are a known-good plan.

`verify`: step-level speculative decoding, go/no-go.
  - Cost: the target checks k drafted frames in one forward. A multi-frame forward into an existing KV cache is
    unsupported, so that forward re-runs the context plus the k frames without a cache. It is timed against k cached
    target steps, both at the planner batch size.
  - Agreement: the draft rolls out the clip's actions; the target predicts the same steps from the draft's frames in
    that one pass. Per step: relative L2 and cosine between the draft and target predictions, next to the target's
    own error against the real frame, and how many steps would be accepted at each threshold.

`cascade`: candidate-level cascade in CEM. CEM is that of mpc_utils.cem (same sampler, translation only, L1
objective on the last step, two views weighted 0.5/0.5, elites, momentum).
  - Ranking: along target-only CEM runs, every candidate is also scored by the draft. Reported: how many of the
    target's elites fall in the draft's top M, the target-score shortfall of the elites the cascade would pick, and
    rank correlation.
  - End to end: CEM where the draft scores all N candidates and the target re-scores the draft's top M (elites
    chosen by the target), against target-only and draft-only CEM from the same random draws. The final plan is
    judged by the target's L1 to the goal and by its displacement error against the clip's actions. Wall-clock per
    planning decision is measured.
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .bench import ROOT, holdout_clips, load

AMP = dict(device_type="cuda", dtype=torch.float16)


# ---------------------------------------------------------------- models and clips

def load_model(models_dir, size, steps):
    d = (models_dir / f"wm-scaling-{size}-norms").expanduser().resolve()
    wm, _ = load(d, f"cooldown_{size}_{steps[size]}.pth.tar", "none", False, None, None)
    return wm


def load_encoder(a, steps):
    d = (a.models_dir / f"wm-scaling-{a.draft}-norms").expanduser().resolve()
    return load(d, f"cooldown_{a.draft}_{steps[a.draft]}.pth.tar", "none", False, None, None, True)[0]


class Problem:
    """One clip as a planning problem, with per-model context states (each model has its own KV cache)."""

    def __init__(self, clip, ctx, horizon):
        self.clip, self.ctx, self.horizon = clip, ctx, horizon
        self.actions = clip["action"][0, :, :7].float()  # action[t] takes frame t to t + 1
        self.gt_plan = self.actions[ctx - 1:ctx - 1 + horizon].clone()
        self.gt_plan[:, 3:] = 0  # the planner is translation-only
        self._ctx_states = {}

    def release(self):
        """Drop the cached context states (a 1B batch-1 KV cache is ~0.4 GB)."""
        self._ctx_states.clear()

    def features(self, wm):
        f = self.clip["features"].to("cuda").float()
        return F.layer_norm(f, (f.size(-1),)) if wm.encoder_layernorm else f

    def emb(self, wm):
        import eval_droid_holdout as E
        return torch.tensor([[E.embodiment_id(wm, self.clip["embodiment"][0])]])

    def goal(self, wm):
        return self.features(wm)[:, self.ctx - 1 + self.horizon]  # [1, V, H, W, C]

    def context(self, wm):
        """KV-cached batch-1 context over the first ctx real frames, as policy_client builds it."""
        if id(wm) not in self._ctx_states:
            from app.robo_jepa.world_model import WorldModelState
            f, s = self.features(wm), self.clip["state"].to("cuda").float()
            st = WorldModelState.from_features(features=f[:, :1], states=s[:, :1], view_map=self.clip["view_list"],
                                               embodiment_ids=self.emb(wm)).to("cuda")
            with torch.no_grad(), torch.autocast(**AMP):
                for k in range(1, self.ctx):
                    _, st = wm.step(self.actions[None, k - 1:k], st, no_grad=True, device="cuda", use_cache=True)
                    st.features, st.states = f[:, k:k + 1], s[:, k:k + 1]
            self._ctx_states[id(wm)] = st
        return self._ctx_states[id(wm)]


def rollout(wm, state, plans, action_repeat):
    """Cached rollout of plans [B, H, 7] from a batch-B state; returns the last predicted frame [B, V, H, W, C].

    `state.to` gives the rollout its own cache object (step advances the cache pointer in place), as mpc_utils.cem
    does per batch; without it every later rollout from `state` would start from a corrupted context."""
    hist = state.to("cuda")
    for h in range(plans.shape[1]):
        a = plans[:, h:h + 1].to("cuda") / action_repeat
        for _ in range(action_repeat):
            out, hist = wm.step(a, hist, no_grad=True, device="cuda", use_cache=True)
    return out[:, -1]


def l1_score(goal, pred, view_weights=(0.5, 0.5)):
    """mpc_utils.l1 per view (negative mean |goal - pred| over tokens and channels), view-weighted: higher is better."""
    per_view = -(goal.float() - pred.float()).abs().flatten(2).mean(-1)  # [B, V]
    return (per_view * torch.tensor(view_weights, device=per_view.device)).sum(-1)


class Scorer:
    """Scores candidate plans with one model from one problem's context, in batches of at most `batch`."""

    def __init__(self, wm, problem, batch, action_repeat):
        self.wm, self.batch, self.ar = wm, batch, action_repeat
        self.ctx, self.goal = problem.context(wm), problem.goal(wm)
        self._rep = {}
        self.calls = 0

    def __call__(self, plans):
        scores = []
        with torch.no_grad(), torch.autocast(**AMP):
            for i in range(0, len(plans), self.batch):
                p = plans[i:i + self.batch]
                if len(p) not in self._rep:
                    self._rep[len(p)] = self.ctx.repeat(len(p))
                scores.append(l1_score(self.goal, rollout(self.wm, self._rep[len(p)], p, self.ar)))
                self.calls += p.shape[1] * self.ar
        return torch.cat(scores).cpu()


# ---------------------------------------------------------------- CEM (mpc_utils.cem, single rank, final-step goal)

def sample(mean, std, n, rng, maxnorm):
    H = mean.shape[0]
    r, th1, th2 = rng.uniform(size=(H, n)), rng.uniform(size=(H, n)) * 2 * np.pi, rng.uniform(size=(H, n)) * 2 * np.pi
    xyz = torch.from_numpy(np.stack([r * np.cos(th1) * np.cos(th2), r * np.cos(th1) * np.sin(th2), r * np.sin(th1)],
                                    -1)).float()  # [H, n, 3]
    a = torch.zeros(H, n, 7)
    a[..., :3] = xyz * std[:, None, :3] + mean[:, None, :3]
    norm = a[..., :3].norm(dim=-1, keepdim=True)
    a[..., :3] = torch.where(norm < maxnorm, a[..., :3], a[..., :3] / norm * maxnorm)
    return a.transpose(0, 1).contiguous()  # [n, H, 7]


def cem(score_fn, a, seed, on_iter=None):
    """score_fn(plans) -> (scores used for elite selection [n] (-inf = not evaluated), extra). Returns the mean plan."""
    rng = np.random.default_rng(seed)
    mean = torch.zeros(a.horizon, 7)
    std = torch.zeros(a.horizon, 7)
    std[:, :3] = a.robot_init_std
    for it in range(a.cem_iters):
        plans = sample(mean, std, a.samples, rng, a.maxnorm)
        scores, extra = score_fn(plans)
        if on_iter:
            on_iter(it, plans, scores, extra)
        elites = plans[scores.topk(a.elites).indices]
        mean[:, :3] = elites.mean(0)[:, :3] * (1 - a.momentum_mean) + mean[:, :3] * a.momentum_mean
        std[:, :3] = elites.std(0)[:, :3] * (1 - a.momentum_std) + std[:, :3] * a.momentum_std
    return mean


def cascade_scorer(draft, target, m):
    def fn(plans):
        d = draft(plans)
        top = d.topk(m).indices
        s = torch.full((len(plans),), -float("inf"))
        s[top] = target(plans[top])
        return s, d
    return fn


# ---------------------------------------------------------------- stats helpers

def ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype)
    return r


def spearman(x, y):
    return float(torch.corrcoef(torch.stack([ranks(x), ranks(y)]))[0, 1])


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


# ---------------------------------------------------------------- verify: step-level speculative decoding

def multi_frame_forward(wm, problem, frames, poses, actions):
    """One uncached target forward over [B, T] frames; out[:, i] predicts frame i + 1 (the target's verify pass)."""
    from app.robo_jepa.embodiment_preprocessing import get_action_preprocessor, resolve_embodiment_name
    emb = problem.emb(wm).repeat(frames.shape[0], 1).to("cuda")
    name = resolve_embodiment_name(emb, getattr(wm.model, "embodiment_list", None))
    acts = get_action_preprocessor(name)(actions.to("cuda"), wm.model.action_dim)
    vm = problem.clip["view_list"].repeat(frames.shape[0], 1).to("cuda")
    out, _, _, _ = wm.forward(frames, acts, states=poses, view_map=vm, embodiment_ids=emb)
    return out


def seq_rollout(wm, state, actions):
    """Cached rollout of actions [B, K, 7] from a context state; returns predicted frames [B, K, ...] and poses."""
    st, feats, poses = state.to("cuda"), [], []  # own cache object, see rollout()
    for k in range(actions.shape[1]):
        out, st = wm.step(actions[:, k:k + 1].to("cuda"), st, no_grad=True, device="cuda", use_cache=True)
        feats.append(out[:, -1:])
        poses.append(st.states)
    return torch.cat(feats, 1), torch.cat(poses, 1)


def flat(x):
    return x.float().flatten(1)


def rel_l2(x, y):  # per sample, ||x - y|| / ||y||
    return ((flat(x) - flat(y)).norm(dim=1) / flat(y).norm(dim=1))


def token_cos(x, y):  # per sample, cosine over channels averaged over views and tokens
    return F.cosine_similarity(x.float(), y.float(), dim=-1).flatten(1).mean(1)


def verify_test(draft, target, problems, a):
    C, K = a.ctx_frames, a.verify_steps
    rows = {"cost": [], "agree": []}
    # cost: k cached target steps vs one uncached forward over C + k frames, batch a.batch_size
    p0 = problems[0]
    acts = p0.actions[None, C - 1:C - 1 + K].repeat(a.batch_size, 1, 1)
    f = p0.features(target)[:, :C].repeat(a.batch_size, 1, 1, 1, 1, 1)
    s = p0.clip["state"][:, :C].float().to("cuda").repeat(a.batch_size, 1, 1)
    ctx_rep = p0.context(target).repeat(a.batch_size)
    with torch.no_grad(), torch.autocast(**AMP):
        pred, ppos = seq_rollout(target, ctx_rep, acts)
        for k in sorted({1, 2, 3, 5, K}):
            if k > K:
                continue
            frames = torch.cat([f, pred[:, :k - 1].float()], 1)
            poses = torch.cat([s, ppos[:, :k - 1].float()], 1)
            all_acts = torch.cat([p0.actions[None, :C - 1].repeat(a.batch_size, 1, 1), acts[:, :k]], 1)
            t_seq, t_par = [], []
            for i in range(a.iters + 3):
                _, ts = timed(lambda: seq_rollout(target, ctx_rep, acts[:, :k]))
                _, tp = timed(lambda: multi_frame_forward(target, p0, frames, poses, all_acts))
                if i >= 3:
                    t_seq.append(ts)
                    t_par.append(tp)
            ts, tp = float(np.median(t_seq)) * 1e3, float(np.median(t_par)) * 1e3
            rows["cost"].append({"k": k, "seq_ms": ts, "verify_ms": tp, "verify_over_seq": tp / ts})
            print(f"  k={k}: {k} cached steps {ts:.1f} ms, one {C + k - 1}-frame verify pass {tp:.1f} ms "
                  f"({tp / ts:.2f}x)", flush=True)
    del ctx_rep, pred, ppos, frames, poses
    p0.release()
    gc.collect()
    torch.cuda.empty_cache()
    # agreement on real clips
    for i, p in enumerate(problems):
        acts = p.actions[None, C - 1:C - 1 + K]
        real = p.features(target)[:, C:C + K]
        with torch.no_grad(), torch.autocast(**AMP):
            d, dpos = seq_rollout(draft, p.context(draft), acts)
            t, tpos = seq_rollout(target, p.context(target), acts)
            ctx_f, ctx_s = p.features(target)[:, :C], p.clip["state"][:, :C].float().to("cuda")
            all_acts = torch.cat([p.actions[None, :C - 1], acts], 1)
            v = multi_frame_forward(target, p, torch.cat([ctx_f, d[:, :K - 1].float()], 1),
                                    torch.cat([ctx_s, dpos[:, :K - 1].float()], 1), all_acts)[:, C - 1:]
            vt = multi_frame_forward(target, p, torch.cat([ctx_f, t[:, :K - 1].float()], 1),
                                     torch.cat([ctx_s, tpos[:, :K - 1].float()], 1), all_acts)[:, C - 1:]
        for j in range(K):
            rows["agree"].append({
                "clip": i, "step": j + 1,
                "draft_vs_verify_rel_l2": float(rel_l2(d[:, j], v[:, j])),
                "draft_vs_verify_cos": float(token_cos(d[:, j], v[:, j])),
                "target_vs_real_rel_l2": float(rel_l2(t[:, j], real[:, j])),
                "target_vs_real_cos": float(token_cos(t[:, j], real[:, j])),
                "draft_vs_real_rel_l2": float(rel_l2(d[:, j], real[:, j])),
                "uncached_vs_cached_rel_l2": float(rel_l2(vt[:, j], t[:, j])),  # consistency of the verify pass
            })
        p.release()
    return rows


def accepted_steps(agree, n_clips, K, key, ok):
    """Mean accepted prefix length per clip: steps until the first one failing ok(value)."""
    lens = []
    for c in range(n_clips):
        vals = [r[key] for r in agree if r["clip"] == c]
        n = 0
        while n < K and ok(vals[n]):
            n += 1
        lens.append(n)
    return float(np.mean(lens))


def verify_md(rows, a, t_draft, t_target, n_clips):
    K = a.verify_steps
    lines = ["### Verify cost (target, batch %d, %d context frames)" % (a.batch_size, a.ctx_frames), "",
             "| k drafted steps | k cached target steps | one verify pass | ratio |", "|---|---|---|---|"]
    for r in rows["cost"]:
        lines.append(f"| {r['k']} | {r['seq_ms']:.1f} ms | {r['verify_ms']:.1f} ms | {r['verify_over_seq']:.2f}x |")
    lines += ["", f"### Agreement on {n_clips} DROID clips (clip actions, mean over clips)", "",
              "| step | draft vs target: rel L2 | cos | target vs real: rel L2 | cos | draft vs real: rel L2 |",
              "|---|---|---|---|---|---|"]
    for j in range(1, K + 1):
        rs = [r for r in rows["agree"] if r["step"] == j]
        m = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        lines.append(f"| {j} | {m('draft_vs_verify_rel_l2'):.3f} | {m('draft_vs_verify_cos'):.4f} | "
                     f"{m('target_vs_real_rel_l2'):.3f} | {m('target_vs_real_cos'):.4f} | "
                     f"{m('draft_vs_real_rel_l2'):.3f} |")
    cons = max(r["uncached_vs_cached_rel_l2"] for r in rows["agree"])
    lines += ["", f"Verify-pass consistency (target re-checking its own rollout, uncached vs cached): max rel L2 "
                  f"{cons:.4f}.", "", f"### Accepted steps out of {K} (mean over clips)", "",
              "| criterion | accepted |", "|---|---|"]
    for tau in (0.05, 0.1, 0.2, 0.3):
        lines.append(f"| rel L2 ≤ {tau} | {accepted_steps(rows['agree'], n_clips, K, 'draft_vs_verify_rel_l2', lambda v, t=tau: v <= t):.2f} |")
    for tau in (0.99, 0.98, 0.95, 0.9):
        lines.append(f"| cos ≥ {tau} | {accepted_steps(rows['agree'], n_clips, K, 'draft_vs_verify_cos', lambda v, t=tau: v >= t):.2f} |")
    cost = {r["k"]: r for r in rows["cost"]}
    if K in cost:
        best = K * t_target / (K * t_draft + cost[K]["verify_ms"] / cost[K]["seq_ms"] * K * t_target)
        lines += ["", f"Upper bound, all {K} drafted steps accepted: {K} target steps cost {K * t_target:.0f} ms; "
                      f"{K} draft steps + one verify pass cost {K * t_draft + cost[K]['verify_ms'] / cost[K]['seq_ms'] * K * t_target:.0f} ms "
                      f"({best:.2f}x)."]
    return "\n".join(lines)


# ---------------------------------------------------------------- cascade

def cascade_test(draft, target, problems, a):
    rank_rows, e2e_rows = [], []
    for ci, p in enumerate(problems):
        D = Scorer(draft, p, a.batch_size, a.action_repeat)
        T = Scorer(target, p, a.batch_size, a.action_repeat)
        seed = a.seed * 100003 + ci

        def judge(plan):
            return float(T(plan[None])[0])

        gt = judge(p.gt_plan)

        # target-only CEM; the draft also scores the same candidates (its time is subtracted)
        extra_s = [0.0]

        def record(it, plans, s_t, _):
            s_d, dt = timed(lambda: D(plans))
            extra_s[0] += dt
            row = {"clip": ci, "iter": it, "spearman": spearman(s_d, s_t), "spread": float(s_t.std())}
            top_t = set(s_t.topk(a.elites).indices.tolist())
            true_elite = s_t.topk(a.elites).values.mean()
            for m in a.rescore:
                top_d = s_d.topk(m).indices
                picked = s_t[top_d].topk(min(a.elites, m)).values.mean()
                row[f"recall@{m}"] = len(top_t & set(top_d.tolist())) / a.elites
                row[f"shortfall@{m}"] = float((true_elite - picked) / (s_t.std() + 1e-12))
            rank_rows.append(row)

        variants = [("target", lambda pl: (T(pl), None))]
        variants += [(f"cascade M={m}", cascade_scorer(D, T, m)) for m in a.rescore]
        variants += [("draft", lambda pl: (D(pl), None))]
        for name, fn in variants:
            hook = record if name == "target" and not a.no_ranking else None
            extra_s[0] = 0.0
            c_d, c_t = D.calls, T.calls
            plan, secs = timed(lambda: cem(fn, a, seed, on_iter=hook))
            n_d, n_t = D.calls - c_d, T.calls - c_t
            if hook:
                n_d = 0
            disp = float((plan[:, :3].sum(0) - p.gt_plan[:, :3].sum(0)).norm())
            e2e_rows.append({"clip": ci, "variant": name, "target_l1": -judge(plan), "gt_target_l1": -gt,
                             "disp_err_m": disp, "plan_s": secs - extra_s[0], "draft_calls": n_d,
                             "target_calls": n_t})
        last = [r for r in e2e_rows if r["clip"] == ci]
        del D, T, judge, record, variants, fn
        p.release()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  clip {ci}: " + ", ".join(f"{r['variant']} L1 {r['target_l1']:.4f} ({r['plan_s']:.1f}s)" for r in last)
              + f"; clip actions L1 {-gt:.4f}", flush=True)
    return rank_rows, e2e_rows


def cascade_md(rank_rows, e2e_rows, a):
    lines = []
    if rank_rows:
        buckets = [("iteration 1", lambda i: i == 0), ("iterations 2-4", lambda i: 1 <= i <= 3),
                   (f"iterations 5-{a.cem_iters}", lambda i: i >= 4)]
        head = ["CEM stage", "Spearman"] + [f"elites in draft top {m}" for m in a.rescore] + \
               [f"shortfall M={m}" for m in a.rescore]
        lines += [f"### Ranking: draft vs target on the same candidates (N = {a.samples}, {a.elites} elites)", "",
                  "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for label, sel in buckets:
            rs = [r for r in rank_rows if sel(r["iter"])]
            if not rs:
                continue
            m = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
            cells = [label, f"{m('spearman'):.2f}"] + [f"{m(f'recall@{x}') * 100:.0f}%" for x in a.rescore] + \
                    [f"{m(f'shortfall@{x}'):.2f} σ" for x in a.rescore]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "Shortfall: how much worse (target score, in units of the candidates' score std) the elites "
                      "picked from the draft's top M are than the target's true elites.", ""]
    names = list(dict.fromkeys(r["variant"] for r in e2e_rows))
    ref = {r["clip"]: r for r in e2e_rows if r["variant"] == "target"}
    lines += [f"### End to end: one planning decision per clip ({len(ref)} clips, {a.cem_iters} CEM iterations)", "",
              "| variant | target L1 to goal | vs target-only | displacement error | time / decision | "
              "speed-up | target calls | draft calls |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        rs = [r for r in e2e_rows if r["variant"] == n]
        m = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        rel = np.mean([r["target_l1"] / ref[r["clip"]]["target_l1"] - 1 for r in rs]) * 100
        sp = np.mean([ref[r["clip"]]["plan_s"] for r in rs]) / m("plan_s")
        lines.append(f"| {n} | {m('target_l1'):.4f} | {rel:+.2f}% | {m('disp_err_m') * 100:.1f} cm | "
                     f"{m('plan_s'):.1f} s | {sp:.2f}x | {m('target_calls'):.0f} | {m('draft_calls'):.0f} |")
    gt = np.mean([r["gt_target_l1"] for r in ref.values()])
    lines += ["", f"Clip's own actions (translation only), judged by the target: L1 {gt:.4f}. Target L1 is the "
                  "planner's objective under the target model (lower is better); displacement error is the distance "
                  "between the plan's and the clip's net xyz motion."]
    return "\n".join(lines)


# ---------------------------------------------------------------- entry point

def run(a, steps):
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from . import fast_planner
    fast_planner.apply()
    torch.set_grad_enabled(False)
    n = max(a.n_verify_clips if "verify" in a.tests else 0, a.n_cascade_clips if "cascade" in a.tests else 0)
    clips = holdout_clips(str(a.holdout_data), lambda: load_encoder(a, steps), a.clip_pool, a.clip_seed)[:n]
    need = a.ctx_frames + max(a.verify_steps, a.horizon)
    if clips[0]["features"].shape[1] < need:
        raise ValueError(f"clips have {clips[0]['features'].shape[1]} frames, need {need}")
    print(f"loading draft {a.draft} and target {a.target}", flush=True)
    draft, target = load_model(a.models_dir, a.draft, steps), load_model(a.models_dir, a.target, steps)
    out = {"args": {k: str(v) for k, v in vars(a).items()}, "device": torch.cuda.get_device_name()}
    md = [f"Draft {a.draft}, target {a.target} · {out['device']} · fp16 autocast · DROID holdout clips "
          f"(seed {a.clip_seed}) · {a.ctx_frames} context frames"]

    # per-step predictor latency of each model at the planner batch size (cached step after the context)
    p0 = Problem(clips[0], a.ctx_frames, a.horizon)
    lat = {}
    for name, wm in (("draft", draft), ("target", target)):
        st = p0.context(wm).repeat(a.batch_size)
        plans = p0.gt_plan[None].repeat(a.batch_size, 1, 1)
        with torch.no_grad(), torch.autocast(**AMP):
            ts = [timed(lambda: rollout(wm, st, plans, 1))[1] for _ in range(a.iters + 3)][3:]
        lat[name] = float(np.median(ts)) * 1e3 / a.horizon
    out["step_ms"] = lat
    del st
    p0.release()
    md.append(f"\nPredictor step at batch {a.batch_size}: draft {lat['draft']:.1f} ms, target {lat['target']:.1f} ms "
              f"({lat['target'] / lat['draft']:.1f}x).")
    print(md[-1].strip(), flush=True)

    if "verify" in a.tests:
        print("== verify", flush=True)
        probs = [Problem(c, a.ctx_frames, a.horizon) for c in clips[:a.n_verify_clips]]
        out["verify"] = verify_test(draft, target, probs, a)
        md += ["", "## Step-level speculative decoding", "",
               verify_md(out["verify"], a, lat["draft"], lat["target"], len(probs))]
    if "cascade" in a.tests:
        print("== cascade", flush=True)
        probs = [Problem(c, a.ctx_frames, a.horizon) for c in clips[:a.n_cascade_clips]]
        out["cascade_ranking"], out["cascade_e2e"] = cascade_test(draft, target, probs, a)
        md += ["", "## Candidate-level cascade", "",
               f"CEM: N = {a.samples} in batches of {a.batch_size}, {a.elites} elites, {a.cem_iters} iterations, "
               f"horizon {a.horizon} × action repeat {a.action_repeat}, maxnorm {a.maxnorm}, init std "
               f"{a.robot_init_std}, momentum mean/std {a.momentum_mean}/{a.momentum_std}.", "",
               cascade_md(out["cascade_ranking"], out["cascade_e2e"], a)]
    text = "\n".join(md) + "\n"
    print("\n" + text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2))
        a.out.with_suffix(".md").write_text(text)
        print(f"wrote {a.out} and {a.out.with_suffix('.md')}")
    del draft, target
    gc.collect()
    torch.cuda.empty_cache()
