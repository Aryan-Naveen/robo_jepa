# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Candidate-level self-speculation: the target's own weights at a reduced token budget as the draft.

Michal's candidate-level speculation works on DROID latents (22M draft, 0.95 of the elites kept at 0.58 of the
cost) and fails in the simulator (Spearman 0.26 against 0.80 on DROID, decaying to 0.11 by the sixth CEM
iteration). The int8 1B predictor, by contrast, reaches 0.99 inside the simulator. The difference between those
two is not size, it is whether the draft is the same function: int8 perturbs the target's numerics, a 22M model
replaces it.

Y1-Y3 found the sharper version of that. `experiments/selfdraft.py` cut the target's DEPTH and the ranking
collapsed to about zero against the planner's fixed goal, because a truncated stream's latents sit 0.35-0.84
outside the target's output space -- sharing weights is not sharing output space. Reducing the token budget keeps
every block and the same `predictor_norm` / `predictor_proj` head, so the output space is preserved by
construction. That is the one knob that makes the draft cheaper without making it a different function.

Two reductions, neither of which needs any change to the model:
  * `--draft-views 1`: the draft sees one camera instead of two, halving the visual tokens per frame.
  * `--draft-ctx N`: the draft carries fewer context frames in its KV cache than the target.

This is CANDIDATE-level, not frame-level. Michal's Experiment 1 measured a parallel verify pass over K frames at
0.97-1.14x of K sequential steps at the planner's batch of 16, which rules out frame-level draft-verify for any
draft however cheap. A cascade has no verify pass: the draft scores all N candidates, the target re-scores only
its best M, and the cost is `draft + M/N`. `experiments/tokencost.py` measures the cost half; this file measures
whether the ranking survives.

    # mechanics only, no data. CANNOT support or refute the hypothesis -- see the warning it prints.
    python -m experiments.tokendraft smoke --model-size 300m --models-dir models

    # the real measurement, once the DROID holdout clips are encoded
    python -m experiments.tokendraft run --model-size 1b --models-dir models \
        --clips /path/to/droid_holdout_clips_n1024_s2026.pt --out results/tokendraft/1b.json
"""

import argparse
import gc
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ELITES = 4            # CEM elites at N = 64 in experiments/runner.py (0.02 * 64 -> min 4)
TOP_MS = (8, 16, 32)


# ------------------------------------------------------------------------------------------- rank metrics
def spearman(a, b):
    """Rank correlation of two 1-D score vectors, without scipy."""
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra @ rb) / (ra.norm() * rb.norm()).clamp(min=1e-12))


def elites_kept(target_scores, draft_scores, n_elites=ELITES, top_m=32):
    """Share of the target's `n_elites` best candidates that survive in the draft's best `top_m`.
    A random ranking keeps top_m / len(scores) of them, which is the number to beat."""
    tgt = set(target_scores.argsort(descending=True)[:n_elites].tolist())
    drf = set(draft_scores.argsort(descending=True)[:top_m].tolist())
    return len(tgt & drf) / max(1, len(tgt))


def same_best(target_scores, draft_scores):
    return float(target_scores.argmax() == draft_scores.argmax())


def regret_rank(target_scores, draft_scores):
    """Where the draft's favourite sits in the target's own ranking. 0 is perfect, n-1 is worst."""
    order = target_scores.argsort(descending=True).tolist()
    return order.index(int(draft_scores.argmax()))


def break_even_m(draft_cost, n_candidates):
    """Largest M for which `draft_cost + M/N < 1`. None when no M >= 1 saves anything."""
    m = int((1.0 - draft_cost) * n_candidates)
    return m if m >= 1 else None


# ------------------------------------------------------------------------------------------- scoring
def l1_score(goal, predicted):
    """The planner's cost: -mean|pred - goal| over the flattened grid, averaged over views. [N] higher is better.

    `goal` must carry the same views as `predicted`; a one-view draft is scored against the goal's first view,
    which is what a one-view draft would actually see.
    """
    v = predicted.shape[2]
    g = goal[:, :, :v].flatten(3, 5).float()
    p = predicted[:, :, :v].flatten(3, 5).float()
    return (-(g - p).abs().mean(-1)).mean(-1).reshape(-1)


def population(base_action, n, mode, spread=0.03, broad=0.15, seed=0):
    """Michal's construction: candidate 0 is the recorded motion, the rest are either small perturbations of it
    (a converged CEM population) or draws from a wide ball (an early one)."""
    g = torch.Generator().manual_seed(seed)
    horizon = base_action.shape[0]
    cand = base_action.unsqueeze(0).repeat(n, 1, 1)
    noise = torch.randn(n - 1, horizon, 3, generator=g) * (spread if mode == "converged" else broad)
    if mode == "broad":
        cand[1:, :, :3] = noise
    else:
        cand[1:, :, :3] += noise
    cand[..., 3:] = 0
    return cand


# ------------------------------------------------------------------------------------------- harness
def rank_agreement(wm, cand, goal, ctx_frames, draft_views, draft_ctx, target_views, seed):
    """Roll the population out twice with the SAME weights -- once at full budget, once at the draft's -- and
    compare the two rankings."""
    from .bench import planner_state, rollout
    n = cand.shape[0]
    tgt = rollout(wm, planner_state(wm, n, ctx_frames, seed=seed, views=target_views),
                  cand.to("cuda")).features.detach()
    t_scores = l1_score(goal, tgt)
    del tgt
    gc.collect(); torch.cuda.empty_cache()

    drf = rollout(wm, planner_state(wm, n, draft_ctx, seed=seed, views=draft_views),
                  cand.to("cuda")).features.detach()
    d_scores = l1_score(goal, drf)
    del drf
    gc.collect(); torch.cuda.empty_cache()

    row = {"spearman": spearman(d_scores, t_scores), "same_best": same_best(t_scores, d_scores),
           "regret_rank": regret_rank(t_scores, d_scores), "n": n}
    for m in TOP_MS:
        row[f"elites_top{m}"] = elites_kept(t_scores, d_scores, top_m=m)
        row[f"random_top{m}"] = m / n
    return row


def aggregate(rows):
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


def table(results):
    head = f"{'budget':<22}{'spearman':>10}" + "".join(f"{'el/' + str(m):>9}" for m in TOP_MS) + f"{'regret':>9}"
    lines = [head, "-" * len(head)]
    for name, agg in results.items():
        lines.append(f"{name:<22}{agg['spearman']:>10.3f}"
                     + "".join(f"{agg['elites_top' + str(m)]:>9.2f}" for m in TOP_MS)
                     + f"{agg['regret_rank']:>9.1f}")
    rnd = results[next(iter(results))]
    lines.append(f"{'(random ranking)':<22}{0.0:>10.3f}"
                 + "".join(f"{rnd['random_top' + str(m)]:>9.2f}" for m in TOP_MS)
                 + f"{(rnd['n'] - 1) / 2:>9.1f}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "smoke"):
        s = sub.add_parser(name)
        s.add_argument("--model-size", required=True)
        s.add_argument("--models-dir", default="models")
        s.add_argument("--model-dir", default=None,
                       help="the checkpoint directory itself, overriding the wm-scaling-<size>-norms convention")
        s.add_argument("--weights", default=None, help="weights filename inside the checkpoint directory")
        s.add_argument("--candidates", type=int, default=64)
        s.add_argument("--horizon", type=int, default=5)
        s.add_argument("--ctx-frames", type=int, default=4, help="the target's context")
        s.add_argument("--draft-views", type=int, default=1)
        s.add_argument("--draft-ctx", type=int, default=None, help="the draft's context (default: the target's)")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", default=None)
        if name == "run":
            s.add_argument("--clips", required=True)
            s.add_argument("--max-problems", type=int, default=32)
        else:
            s.add_argument("--problems", type=int, default=2)
    a = p.parse_args()
    draft_ctx = a.draft_ctx or a.ctx_frames

    from .bench import load, planner_state, rollout
    from .runner import STEPS

    if a.cmd == "smoke":
        print("SMOKE: synthetic Gaussian latents. Checks the plumbing and that the metrics are in range. It\n"
              "CANNOT support or refute the hypothesis: random latents have no static background, so a\n"
              "one-view or short-context draft loses something quite different from what it loses on real\n"
              "frames. Read these numbers as mechanics only.\n")
    if a.cmd == "run":
        raise SystemExit("--clips path given, but the encoded-clip reader is not validated yet: the DROID "
                         "holdout is staged and not yet converted or encoded. Run `smoke` until it is.")

    model_dir = Path(a.model_dir) if a.model_dir else Path(a.models_dir) / f"wm-scaling-{a.model_size}-norms"
    weights = a.weights or f"cooldown_{a.model_size}_{STEPS[a.model_size]}.pth.tar"
    wm, _ = load(model_dir.resolve(), weights, "none", False, None, None)

    results = {}
    for label, dv, dc in (("views 1 (half tokens)", a.draft_views, a.ctx_frames),
                          (f"ctx {draft_ctx} of {a.ctx_frames}", 2, draft_ctx),
                          ("full (control)", 2, a.ctx_frames)):
        rows = []
        for i in range(a.problems):
            seed = a.seed + i
            base = torch.randn(a.horizon, 7, generator=torch.Generator().manual_seed(seed)) * 0.05
            base[3:] = 0
            cand = population(base, a.candidates, "converged", seed=seed)
            goal = rollout(wm, planner_state(wm, 1, a.ctx_frames, seed=seed, views=2),
                           base.unsqueeze(0).to("cuda")).features.detach()
            rows.append(rank_agreement(wm, cand, goal, a.ctx_frames, dv, dc, 2, seed))
            del goal
            gc.collect(); torch.cuda.empty_cache()
        results[label] = aggregate(rows)
        print(f"  done: {label}", flush=True)

    print("\n" + table(results))
    print("\nThe control must score ~1.0: it is the target compared with itself, so anything lower is a bug\n"
          "in the harness rather than a property of the draft.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"size": a.model_size, "mode": a.cmd, "results": results}, indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
