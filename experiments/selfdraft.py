# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Depth-truncated self-draft: can the target's own first k blocks rank planning candidates?

Michal's candidate-level speculation ranks candidates with a SEPARATE small predictor and gets Spearman 0.26 in
the simulator. Two explanations fit that and his data cannot separate them: (a) a 22M model is simply a different
model with different biases, or (b) ranking candidates inside a CONVERGED CEM population is intrinsically hard,
because the candidates are nearly identical and any approximation destroys the small differences that order them.

Truncating the target itself removes (a) entirely: the draft shares every weight with the target and writes into
the same latent space by construction. So if a depth-k draft also ranks badly, the answer is (b), and that
explains "agreement falls towards chance as CEM narrows" with a mechanism rather than an observation.

Logit-lens style: run the first k blocks, then the model's existing predictor_norm + predictor_proj. There is no
early-exit head, so absolute predictions will be poor; the claim is only about RANKING, which is all the planner
needs.

Cost is the planner's: mean absolute difference between the predicted frame and a goal latent. Candidate 0 is the
"true" action sequence that generated the goal; `--population converged` perturbs it slightly (a late CEM
population) and `--population broad` draws widely (an early one).

    python -m experiments.selfdraft --model-size 300m --models-dir models --population converged
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 450, "8b": 300}


def spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean(); rb = rb - rb.mean()
    return float((ra @ rb) / (ra.norm() * rb.norm()).clamp(min=1e-12))


def find_blocks(model):
    """The ModuleList of transformer blocks, and its parent, found by structure not by name."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 1 and all(
                hasattr(b, "norm1") and hasattr(b, "attn") and hasattr(b, "mlp") for b in mod):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            return parent, attr, list(mod)
    raise RuntimeError("could not find the block ModuleList")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", required=True, choices=sorted(STEPS))
    p.add_argument("--models-dir", default="models")
    p.add_argument("--candidates", type=int, default=128)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--ctx-frames", type=int, default=4)
    p.add_argument("--elites", type=int, default=32)
    p.add_argument("--population", default="converged", choices=["converged", "broad", "mixed"])
    p.add_argument("--spread", type=float, default=0.02)
    p.add_argument("--depths", default=None, help="comma list of k; default every 2 blocks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT))
    from experiments.bench import load, planner_state, rollout

    size = a.model_size
    mdir = Path(a.models_dir) / f"wm-{size}"
    weights = f"cooldown_{size}_{STEPS[size]}k.pth.tar"
    print(f"loading {mdir}/{weights}", flush=True)
    wm, _ = load(mdir, weights, "none", False, 0.7, None, encoder=False)
    parent, attr, blocks = find_blocks(wm.transition_model)
    depth = len(blocks)
    print(f"predictor depth {depth}", flush=True)

    g = torch.Generator().manual_seed(a.seed)
    true_act = torch.randn(1, a.horizon, 7, generator=g) * 0.05
    true_act[..., 3:] = 0
    cand = true_act.repeat(a.candidates, 1, 1)
    if a.population == "broad":
        cand[1:] = torch.randn(a.candidates - 1, a.horizon, 7, generator=g) * 0.05
    elif a.population == "converged":
        cand[1:] += torch.randn(a.candidates - 1, a.horizon, 7, generator=g) * a.spread
    else:
        half = a.candidates // 2
        cand[1:half] += torch.randn(half - 1, a.horizon, 7, generator=g) * a.spread
        cand[half:] = torch.randn(a.candidates - half, a.horizon, 7, generator=g) * 0.05
    cand[..., 3:] = 0

    # The goal is FIXED across depths. In the real planner it is an encoded image, identical for draft and
    # target; letting each depth generate its own goal lets a truncated model's systematic bias cancel out of
    # the difference, which inflates agreement. Compute it once, at full depth.
    setattr(parent, attr, nn.ModuleList(blocks))
    goal = rollout(wm, planner_state(wm, 1, a.ctx_frames, seed=a.seed),
                   true_act.to("cuda")).features.detach().float()

    def costs_at(k):
        """Two cost vectors per depth.

        `fixed` scores against the full-depth goal, which is what a drop-in draft must do: the planner's goal is
        a fixed encoded image, identical for draft and target.
        `own` scores against the goal this same truncated model produces. Any systematic distortion from
        truncation then affects goal and predictions alike and cancels out of the difference.

        The gap between the two is the point: it separates "this depth cannot rank" from "this depth ranks fine
        but its latents do not live in the target's output space".
        """
        setattr(parent, attr, nn.ModuleList(blocks[:k]))
        own_goal = rollout(wm, planner_state(wm, 1, a.ctx_frames, seed=a.seed),
                           true_act.to("cuda")).features.detach().float()
        st = planner_state(wm, a.candidates, a.ctx_frames, seed=a.seed)
        pred = rollout(wm, st, cand.to("cuda")).features.detach().float()
        c_fixed = (pred - goal).abs().flatten(1).mean(1).cpu()
        c_own = (pred - own_goal).abs().flatten(1).mean(1).cpu()
        offset = float((pred.mean(0) - goal.squeeze(0)).abs().mean())
        del st, pred, own_goal       # each depth builds its own KV cache; without this they accumulate
        gc.collect()
        torch.cuda.empty_cache()
        return c_fixed, c_own, offset

    full, full_own, _ = costs_at(depth)
    ks = [int(x) for x in a.depths.split(",")] if a.depths else list(range(2, depth, 2)) + [depth - 1]
    top = set(full.argsort()[:a.elites].tolist())

    rows = []
    print(f"\npopulation={a.population}  N={a.candidates}  M={a.elites}  depth={depth}")
    print(f"{'k':>4} {'k/depth':>8} {'sp_fixed':>9} {'sp_own':>8} {'elite_keep':>11} "
          f"{'best_rank':>10} {'offset':>8} {'cascade':>8}")
    for k in ks:
        c, c_own, offset = costs_at(k)
        sp = spearman(c, full)
        sp_own = spearman(c_own, full)
        keep = len(set(c.argsort()[:a.elites].tolist()) & top) / a.elites
        best_rank = int((full.argsort().argsort())[c.argmin()])
        cascade = k / depth + a.elites / a.candidates      # draft all N at depth k, target top M at full depth
        rows.append({"k": k, "spearman": sp, "spearman_own_goal": sp_own, "elite_keep": keep,
                     "best_rank": best_rank, "offset_vs_goal": offset, "cascade_cost": cascade})
        print(f"{k:4d} {k/depth:8.2f} {sp:9.4f} {sp_own:8.4f} {keep:11.2f} {best_rank:10d} "
              f"{offset:8.4f} {cascade:8.2f}" + ("   <-" if cascade < 1.0 else ""), flush=True)
    setattr(parent, attr, nn.ModuleList(blocks))

    ok = [r for r in rows if r["cascade_cost"] < 1.0 and r["spearman"] >= 0.8]
    print("\nVERDICT:", "usable depth cascade at k=" + str([r["k"] for r in ok]) if ok
          else "no depth k is both cheaper than full depth and ranks at Spearman >= 0.8")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"size": size, "depth": depth, "population": a.population,
                                           "candidates": a.candidates, "elites": a.elites, "rows": rows}, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
