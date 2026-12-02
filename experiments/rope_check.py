# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Bit-identity of the RoPE fast paths (RJ_ROPE, app/robo_jepa/robo_jepa/models/utils/modules.py) on the released
checkpoints, with the planner's saved contexts as inputs.

    python -m experiments.rope_check dump --out <dir> [--sizes 22m 1b] [--contexts <contexts.pt> ...]
    python -m experiments.rope_check compare <reference dir> <dir>

`dump` writes the predicted frames of a fixed set of rollouts, one file per model size. It runs on unmodified code as
well (it only reads RJ_ROPE through the model code), which is how the reference is made. Per saved decision:

- the planner's path: the batch-1 warm-up replayed into a KV cache, the state repeated to 16 candidates, one cached
  step per action under fp16 autocast, with the GPU-state step of experiments/fast_planner.py and with the stock
  WorldModel.step; rollouts of 2 and 5 actions at action_repeat 1 and 2, and one of 10 actions at action_repeat 2
  (20 cached steps on top of the warm-up: 13 frames leave the 8-frame cache);
- the uncached path: full forwards over the growing history under fp16 autocast (4 candidates).

`compare` holds every tensor of <dir> to the reference with torch.equal and prints the largest difference of any
that is not equal; it exits 1 unless all are equal."""

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(os.environ.get("RJ_MAIN", Path.home() / "robo_jepa_main"))  # the checkout holding outputs/
CONTEXTS = [MAIN / "outputs/check/smoke_ctx/trial_00010/contexts.pt",
            MAIN / "outputs/check/hard_1b_n0032_s0_ctx/trial_00000/contexts.pt"]
SHAPES = [(2, 1), (2, 2), (5, 1), (5, 2), (10, 2)]  # (actions, action_repeat); the last is 20 cached steps


def cached(model, context, plans, action_repeat, device="cuda"):
    """experiments.distill.cached_rollout for one batch, also returning how many frames left the cache."""
    from .cascade_planner import DraftContext
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        state = DraftContext.restore(model, context, device)
        hist, preds = state.repeat(len(plans)).to(device), []
        for h in range(plans.shape[1]):
            for _ in range(action_repeat):
                pred, hist = model.step(plans[:, h:h + 1] / action_repeat, hist, no_grad=True, device=device,
                                        use_cache=True, batch=100)
            preds.append(pred)
    return torch.cat(preds, 1).float().cpu(), int(hist.cache.evicted[0])


def plans_for(decision, actions, n):
    """n candidates of `actions` steps from the decision's saved CEM candidates (tiled in time when shorter)."""
    p = decision["iterations"][0]["plans"][:n].float()
    while p.shape[1] < actions:
        p = torch.cat([p, p.flip(1)], 1)
    return p[:, :actions].contiguous()


def dump(a):
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from app.robo_jepa.world_model import WorldModel
    from . import distill, fast_planner
    stock_step = WorldModel.step
    for size in a.sizes:
        model = distill.load_predictor(a.models_dir, size)
        out, evictions = {}, {}
        for path in a.contexts:
            episode = torch.load(path, weights_only=False)
            label = Path(path).parent.parent.name
            decisions = episode["decisions"]
            picked = sorted({0, 1, len(decisions) - 1})
            for i in picked:
                d = decisions[i]
                for step_name, step in (("gpu_step", fast_planner.step_gpu), ("stock_step", stock_step)):
                    WorldModel.step = step
                    for actions, repeat in SHAPES:
                        if step_name == "stock_step" and (actions, repeat) not in ((2, 1), (5, 2)):
                            continue
                        name = f"{label}/decision{d['decision']}/cached_{step_name}_a{actions}_r{repeat}"
                        out[name], evictions[name] = cached(model, d, plans_for(d, actions, a.candidates), repeat)
                        print(f"{size} {name}: {tuple(out[name].shape)}, warm-up {len(d['warmup'])} frames, "
                              f"{evictions[name]} frames evicted", flush=True)
                WorldModel.step = stock_step
                for actions, repeat in ((2, 1), (5, 2)):
                    name = f"{label}/decision{d['decision']}/uncached_a{actions}_r{repeat}"
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        out[name] = distill.full_rollout(model, d, plans_for(d, actions, 4),
                                                         action_repeat=repeat).float().cpu()
                    print(f"{size} {name}: {tuple(out[name].shape)}", flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        from app.robo_jepa.robo_jepa.models.utils import modules
        torch.save({"tensors": out, "evicted": evictions, "rope_mode": getattr(modules, "ROPE_MODE", "unmodified"),
                    "rope_builds": dict(getattr(modules, "ROPE_STATS", {}))}, a.out / f"{size}.pt")
        print(f"{size}: {len(out)} rollouts, most frames evicted {max(evictions.values())}, RoPE mode "
              f"{getattr(modules, 'ROPE_MODE', 'unmodified')}, {getattr(modules, 'ROPE_STATS', {})}", flush=True)
        del model
        torch.cuda.empty_cache()


def compare(a):
    bad = 0
    files = sorted(a.reference.glob("*.pt"))
    if not files:
        raise SystemExit(f"no reference files in {a.reference}")
    lines = []
    for ref_file in files:
        ref, new = torch.load(ref_file), torch.load(a.new / ref_file.name)
        if set(ref["tensors"]) != set(new["tensors"]):
            raise SystemExit(f"{ref_file.name}: the two runs hold different rollouts")
        equal, worst = 0, []
        for name, r in ref["tensors"].items():
            n = new["tensors"][name]
            if r.shape == n.shape and torch.equal(r, n) and ref["evicted"].get(name) == new["evicted"].get(name):
                equal += 1
            else:
                diff = float((r - n).abs().max()) if r.shape == n.shape else float("nan")
                worst.append((diff, float(r.abs().mean()), name))
        evicting = sum(1 for v in ref["evicted"].values() if v > 0)
        lines.append(f"{ref_file.stem}: {equal}/{len(ref['tensors'])} rollouts bit-identical "
                     f"({evicting} of them evict from the cache, up to {max(ref['evicted'].values())} frames); "
                     f"reference mode {ref['rope_mode']}, compared mode {new['rope_mode']}, "
                     f"table builds {new['rope_builds']}")
        for diff, scale, name in sorted(worst, reverse=True):
            lines.append(f"  NOT identical: {name}: largest difference {diff:.3g} (mean magnitude {scale:.3g})")
        bad += len(worst)
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    raise SystemExit(1 if bad else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--sizes", nargs="+", default=["22m", "1b"])
    d.add_argument("--models-dir", type=Path, default=ROOT / "models")
    d.add_argument("--contexts", nargs="+", type=Path, default=CONTEXTS)
    d.add_argument("--candidates", type=int, default=16)
    c = sub.add_parser("compare")
    c.add_argument("reference", type=Path)
    c.add_argument("new", type=Path)
    c.add_argument("--out", type=Path)
    a = p.parse_args()
    {"dump": dump, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
