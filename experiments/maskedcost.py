# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""UNUSED. P2 was dropped on 2026-11-30: it overlaps Multy's `--view-weights`, which landed in main the same
evening (PR #3) and does the same thing one level coarser. Nothing here has been run and nothing imports it.
Kept only as a record of the idea; `experiments/tokendraft.py` is the live work.

Does the planner's cost function throw away the signal that orders candidates?

Michal measures candidate-level speculation failing inside the simulator: the 22M draft's rank correlation with
the 1B target is 0.26 there against 0.80 on DROID clips, and within a decision it decays from 0.58 on the first
CEM iteration to 0.11 by the sixth. Agreement falls as the population narrows. That is read as "small drafts
cannot rank a converged population".

This file tests a different explanation, which is a property of the SCORE rather than of the draft.

`app/robo_jepa/mpc/mpc_utils.py:31` is the planner's objective:

    def l1(a, b):
        return -torch.mean(torch.abs(a - b), dim=-1)

and `:242` calls it on `goal_features.flatten(3, 5)`, which merges H, W and C. So a candidate's score is one mean
over grid_h * grid_w * 1664 = 499,200 numbers per view. The arm covers a handful of the 300 patches; every
candidate matches the static background equally well. When CEM has converged and two candidates differ by a
centimetre, they differ in a few patches, and that difference is divided by 300 while the noise is not. A score
with a bad signal-to-noise ratio is hard for ANY approximate model to reproduce, which would produce exactly the
decay Michal reports, without the draft being at fault.

The fix costs nothing. `objective` is an ordinary argument of `cem()` with `l1` as its default, so a weighted
version drops in. The weights come from where the goal image differs from the current context frame: those are the
patches the task is about. Both tensors are already in hand at the start of a decision, the mask is one
subtraction, and it does not depend on the candidates, so it cannot be gamed by the ranking it is used to produce.

    # mechanics only, no data (see --smoke: it CANNOT support or refute the hypothesis)
    python -m experiments.maskedcost smoke --model-size 100m --models-dir models

    # the real measurement, once an encoded-clip cache exists
    python -m experiments.maskedcost run --model-size 1b --draft-size 22m --models-dir models \
        --clips /path/to/droid_holdout_clips_n1024_s2026.pt --out results/maskedcost/1b_22m.json
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 450, "8b": 300}
ELITES = 4  # CEM elites at N = 64 in experiments/runner.py (0.02 * 64 -> min 4)


# ------------------------------------------------------------------------------------------- rank metrics
def spearman(a, b):
    """Rank correlation of two 1-D score vectors, without scipy."""
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = (ra.norm() * rb.norm()).clamp(min=1e-12)
    return float((ra @ rb) / denom)


def elites_kept(target_scores, draft_scores, n_elites=ELITES, top_m=32):
    """Share of the target's `n_elites` best candidates that survive in the draft's best `top_m`.

    Higher is better; `n_elites / len(scores)` worth of them survive a random ranking of the same size, and
    `top_m / len(scores)` is what a random top-m would contain.
    """
    tgt = set(target_scores.argsort(descending=True)[:n_elites].tolist())
    drf = set(draft_scores.argsort(descending=True)[:top_m].tolist())
    return len(tgt & drf) / max(1, len(tgt))


def same_best(target_scores, draft_scores):
    return float(target_scores.argmax() == draft_scores.argmax())


# ------------------------------------------------------------------------------------------- the masks
def delta_weights(goal, context, keep=0.1, soft=False, eps=1e-8):
    """Per-patch weights from where the goal differs from the current context frame.

    goal, context: [..., V, H, W, C] (the last context frame, and the goal). Returns [V, H*W] weights that sum to
    one per view. Candidate-independent by construction: it is computed once per decision, before any candidate is
    rolled out, so it cannot be tuned by the ranking it produces.

    keep: fraction of patches kept when `soft` is False (a hard top-k mask).
    soft: weight every patch by its change magnitude instead of thresholding.
    """
    g = goal.reshape(-1, *goal.shape[-4:])[0]       # [V, H, W, C]
    c = context.reshape(-1, *context.shape[-4:])[0]
    d = (g - c).abs().mean(-1).flatten(1)           # [V, H*W], mean over channels
    if soft:
        return d / d.sum(-1, keepdim=True).clamp(min=eps)
    k = max(1, int(round(keep * d.shape[-1])))
    w = torch.zeros_like(d)
    w.scatter_(-1, d.topk(k, dim=-1).indices, 1.0)
    return w / w.sum(-1, keepdim=True).clamp(min=eps)


def variance_weights(predictions, keep=0.1, eps=1e-8):
    """Per-patch weights from how much the CANDIDATES disagree. [N, ..., V, H, W, C] -> [V, H*W].

    This is a diagnostic upper bound, not a usable planner mask: it is computed from the candidates it then ranks,
    so a planner using it would be choosing its own yardstick. It answers "how much is there to gain if the mask
    were perfect?" and should always be reported beside `delta_weights`, never instead of it.
    """
    p = predictions.reshape(predictions.shape[0], -1, *predictions.shape[-4:])[:, 0]   # [N, V, H, W, C]
    d = p.float().std(0).mean(-1).flatten(1)                                           # [V, H*W]
    k = max(1, int(round(keep * d.shape[-1])))
    w = torch.zeros_like(d)
    w.scatter_(-1, d.topk(k, dim=-1).indices, 1.0)
    return w / w.sum(-1, keepdim=True).clamp(min=eps)


def masked_l1(patch_weights, channels=1664):
    """An `objective(goal, predicted)` for `mpc_utils.cem`, weighting patches by `patch_weights`.

    Matches the stock signature: inputs are [..., V, H*W*C] (what `flatten(3, 5)` produces at the call site) and
    the result is [..., V], higher is better. With uniform weights this is exactly `mpc_utils.l1`.
    """
    def objective(a, b):
        lead, views, d = b.shape[:-2], b.shape[-2], b.shape[-1]
        patches = d // channels
        diff = (a - b).abs().reshape(*lead, views, patches, channels).mean(-1)   # [..., V, P]
        w = patch_weights.to(device=diff.device, dtype=diff.dtype)
        if w.dim() == 1:
            w = w.unsqueeze(0).expand(views, -1)
        return -(diff * w).sum(-1) / w.sum(-1).clamp(min=1e-8)
    return objective


def stock_l1(a, b):
    """`mpc_utils.l1`, duplicated here so the comparison does not depend on importing the planner."""
    return -torch.mean(torch.abs(a - b), dim=-1)


# ------------------------------------------------------------------------------------------- scoring
def score(goal, predicted, objective, channels=1664):
    """Per-candidate score. goal [1, 1, V, H, W, C], predicted [N, 1, V, H, W, C] -> [N], higher is better."""
    g = goal.flatten(3, 5).float()
    p = predicted.flatten(3, 5).float()
    return objective(g, p).mean(-1).reshape(-1)        # mean over views, as the planner does with equal weights


def population(base_action, n, mode, spread=0.03, broad=0.15, seed=0):
    """Michal's candidate construction: candidate 0 is the recorded motion, the rest are either small
    perturbations of it (a converged CEM population) or draws from a wide ball (an early one)."""
    g = torch.Generator().manual_seed(seed)
    horizon = base_action.shape[0]
    cand = base_action.unsqueeze(0).repeat(n, 1, 1)
    scale = spread if mode == "converged" else broad
    noise = torch.randn(n - 1, horizon, 3, generator=g) * scale
    if mode == "broad":                       # replace the translation rather than perturb it
        cand[1:, :, :3] = noise
    else:
        cand[1:, :, :3] += noise
    cand[..., 3:] = 0                         # translation-only, as the runner plans
    return cand


# ------------------------------------------------------------------------------------------- harness
def compare_on_problem(target, draft, state_fn, goal, context, cand, keeps, channels=1664):
    """Roll `cand` out under both models, then score both rollouts under the stock and the masked costs."""
    from .bench import rollout
    tgt_pred = rollout(target, state_fn(cand.shape[0]), cand.to("cuda")).features.detach()
    drf_pred = rollout(draft, state_fn(cand.shape[0]), cand.to("cuda")).features.detach()
    rows = {}
    t_stock = score(goal, tgt_pred, stock_l1, channels)
    d_stock = score(goal, drf_pred, stock_l1, channels)
    rows["stock"] = {"spearman": spearman(d_stock, t_stock),
                     "elites_top32": elites_kept(t_stock, d_stock, top_m=32),
                     "elites_top16": elites_kept(t_stock, d_stock, top_m=16),
                     "same_best": same_best(t_stock, d_stock)}
    for keep in keeps:
        w = delta_weights(goal, context, keep=keep)
        obj = masked_l1(w, channels)
        t_m, d_m = score(goal, tgt_pred, obj, channels), score(goal, drf_pred, obj, channels)
        rows[f"delta_keep{keep}"] = {"spearman": spearman(d_m, t_m),
                                     "elites_top32": elites_kept(t_m, d_m, top_m=32),
                                     "elites_top16": elites_kept(t_m, d_m, top_m=16),
                                     "same_best": same_best(t_m, d_m)}
        wv = variance_weights(tgt_pred, keep=keep)
        objv = masked_l1(wv, channels)
        t_v, d_v = score(goal, tgt_pred, objv, channels), score(goal, drf_pred, objv, channels)
        rows[f"variance_keep{keep}"] = {"spearman": spearman(d_v, t_v),
                                        "elites_top32": elites_kept(t_v, d_v, top_m=32),
                                        "elites_top16": elites_kept(t_v, d_v, top_m=16),
                                        "same_best": same_best(t_v, d_v)}
    del tgt_pred, drf_pred
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def aggregate(per_problem):
    """Mean of each metric over problems, keyed by cost variant."""
    out = {}
    for variant in per_problem[0]:
        out[variant] = {k: sum(p[variant][k] for p in per_problem) / len(per_problem)
                        for k in per_problem[0][variant]}
    return out


def table(agg, populations):
    w = max(len(v) for v in agg[populations[0]]) + 2
    lines = []
    for pop in populations:
        lines.append(f"\n{pop} population")
        lines.append(f"{'cost':<{w}}{'spearman':>10}{'elites/32':>11}{'elites/16':>11}{'same best':>11}")
        for variant, m in agg[pop].items():
            lines.append(f"{variant:<{w}}{m['spearman']:>10.3f}{m['elites_top32']:>11.2f}"
                         f"{m['elites_top16']:>11.2f}{m['same_best']:>11.2f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "smoke"):
        s = sub.add_parser(name)
        s.add_argument("--model-size", required=True, choices=sorted(STEPS), help="the target")
        s.add_argument("--draft-size", default="22m", choices=sorted(STEPS))
        s.add_argument("--models-dir", default="models")
        s.add_argument("--candidates", type=int, default=64)
        s.add_argument("--horizon", type=int, default=5)
        s.add_argument("--ctx-frames", type=int, default=4)
        s.add_argument("--keeps", default="0.05,0.10,0.25")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", default=None)
        if name == "run":
            s.add_argument("--clips", required=True, help="encoded holdout clips (.pt), as experiments/bench.py caches them")
            s.add_argument("--max-problems", type=int, default=32)
        else:
            s.add_argument("--problems", type=int, default=2)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT))
    from .bench import load, planner_state
    from .runner import STEPS as RSTEPS

    keeps = [float(x) for x in a.keeps.split(",")]
    tgt, _ = load((Path(a.models_dir) / f"wm-scaling-{a.model_size}-norms").resolve(),
                  f"cooldown_{a.model_size}_{RSTEPS[a.model_size]}.pth.tar", "none", False, None, None)
    drf, _ = load((Path(a.models_dir) / f"wm-scaling-{a.draft_size}-norms").resolve(),
                  f"cooldown_{a.draft_size}_{RSTEPS[a.draft_size]}.pth.tar", "none", False, None, None)

    if a.cmd == "smoke":
        print("SMOKE: synthetic Gaussian latents. This checks that the code runs and that the metrics are in\n"
              "range. It CANNOT support or refute the hypothesis: random latents have no static background and\n"
              "no arm, so there is nothing for a task mask to select. Read the numbers as plumbing only.\n")

    results = {"target": a.model_size, "draft": a.draft_size, "candidates": a.candidates,
               "horizon": a.horizon, "ctx_frames": a.ctx_frames, "keeps": keeps, "mode": a.cmd}
    for pop in ("broad", "converged"):
        per_problem = []
        n_problems = a.problems if a.cmd == "smoke" else a.max_problems
        for i in range(n_problems):
            seed = a.seed + i
            base = torch.randn(a.horizon, 7, generator=torch.Generator().manual_seed(seed)) * 0.05
            base[3:] = 0
            cand = population(base, a.candidates, pop, seed=seed)

            def state_fn(n, _seed=seed):
                return planner_state(tgt, n, a.ctx_frames, seed=_seed)

            from .bench import rollout
            ctx_state = planner_state(tgt, 1, a.ctx_frames, seed=seed)
            context = ctx_state.features.detach().clone()
            goal = rollout(tgt, ctx_state, base.unsqueeze(0).to("cuda")).features.detach()
            per_problem.append(compare_on_problem(tgt, drf, state_fn, goal, context, cand, keeps))
            print(f"  {pop} problem {i + 1}/{n_problems}", flush=True)
        results[pop] = aggregate(per_problem)

    print(table(results, ["broad", "converged"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
