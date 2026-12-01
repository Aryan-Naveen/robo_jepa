# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""How does a predictor step scale with the NUMBER OF TOKENS, rather than the precision of its arithmetic?

Two measurements bound what quantization can do for this planner. `experiments/fp8_linear.py` found that a clean
2x on every linear buys 1.07x end to end, and Multy's report finds that about half of step time is unfused
elementwise ops and copies rather than matmuls or attention. Precision only touches the arithmetic. Token count
touches everything: attention is quadratic in it, the KV cache is linear in it, and so is every elementwise pass
and copy over the activations -- the half that quantization cannot reach.

So before building an adaptive token selector (SOAR, arXiv 2611.27639, reports 2.3-2.5x on frozen JEPA-WM
checkpoints by keeping the smallest token budget that preserves the candidate RANKING; COSTGRAD, arXiv
2610.10274, reports ~2.6x at 50% sparsity), the cheap question is what the ceiling is here. This file measures it
with no data, no simulator and no encoder: it times the planner's own KV-cached rollout while varying the tokens
per frame (camera views) and the context length, which `experiments/bench.py:planner_state` already parameterises.

The measurement is the cost half of a candidate-level self-draft: the same 1B weights at a reduced token budget
scoring all N candidates, with the full 1B re-scoring its best M. A cascade costs `draft + M/N` of the target, so
this file also prints the largest M at which a given draft still saves time. It does NOT measure fidelity -- how
well a sparse-token rollout preserves the ranking is the other half, and it needs real latents.

Frame-level draft-verify is NOT the scheme here. Michal's Experiment 1 measured one parallel verify pass over K
frames costing 0.97-1.14x of K sequential steps at the planner's batch of 16, which rules out frame-level
speculation for any draft, however cheap -- the verify alone costs what the work costs. Candidate-level
speculation has no verify pass: the target simply re-scores a subset, so that bound does not apply.

Run this at 300M and 1B, not 100M. In Multy's fast benchmark (FAST_BENCHMARK.md) a 100M decision is 2.9 s against
about 42 s of episode start-up and 5 s per step of simulator, and he notes planning is no longer the main cost
there; 300M is 6.5 s and 1B an estimated 11-14 s, where the predictor still dominates.

    python -m experiments.tokencost --model-size 1b --models-dir models --out results/tokencost/1b.json
    python -m experiments.tokencost --model-size 300m --models-dir models --out results/tokencost/300m.json
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def time_rollout(wm, samples, horizon, ctx_frames, views, iters=7, warmup=3):
    """Median ms per predictor step for a planner-shaped KV-cached rollout, plus the KV cache size."""
    from .bench import planner_state, rollout
    state = planner_state(wm, samples, ctx_frames, views=views)
    actions = torch.randn(samples, horizon, 7, generator=torch.Generator().manual_seed(1)) * 0.05
    actions[..., 3:] = 0
    for _ in range(warmup):
        rollout(wm, state, actions)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        hist = rollout(wm, state, actions)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    kv = sum(t.numel() * t.element_size() for t in hist.cache.keys + hist.cache.values)
    med = sorted(times)[len(times) // 2]
    del state, hist
    gc.collect()
    torch.cuda.empty_cache()
    return {"step_ms": med * 1e3 / horizon, "kv_cache_mb": kv / 2**20}


def break_even_m(draft_cost, n_candidates):
    """Largest M for which a cascade (draft scores all N, target re-scores the best M) is cheaper than the
    target alone: draft_cost + M/N < 1. Returns None when no M > 0 saves anything."""
    m = int((1.0 - draft_cost) * n_candidates)
    return m if m >= 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", required=True)
    p.add_argument("--models-dir", default="models")
    p.add_argument("--model-dir", default=None,
                   help="the checkpoint directory itself, overriding the wm-scaling-<size>-norms convention "
                        "that bench.py assumes (checkouts laid out as wm-<size>, per scripts/evals/README.md, "
                        "need this)")
    p.add_argument("--weights", default=None, help="weights filename inside the checkpoint directory")
    p.add_argument("--samples", type=int, default=16, help="the planner's batch")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--ctx-list", default="4,2,1")
    p.add_argument("--views-list", default="2,1")
    p.add_argument("--candidates", type=int, default=64, help="N, for the break-even arithmetic")
    p.add_argument("--iters", type=int, default=7)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    from .bench import load
    from .runner import STEPS

    model_dir = Path(a.model_dir) if a.model_dir else Path(a.models_dir) / f"wm-scaling-{a.model_size}-norms"
    weights = a.weights or f"cooldown_{a.model_size}_{STEPS[a.model_size]}.pth.tar"
    wm, _ = load(model_dir.resolve(), weights, "none", False, None, None)
    tm = wm.transition_model
    per_view = tm.grid_height * tm.grid_width

    ctxs = [int(x) for x in a.ctx_list.split(",")]
    views_list = [int(x) for x in a.views_list.split(",")]
    ref = None
    rows = []
    for views in views_list:
        for ctx in ctxs:
            r = time_rollout(wm, a.samples, a.horizon, ctx, views, iters=a.iters)
            tokens = views * per_view
            cached = tokens * ctx
            row = {"views": views, "ctx_frames": ctx, "tokens_per_frame": tokens, "cached_tokens": cached, **r}
            if ref is None:
                ref = row
            row["cost_vs_ref"] = row["step_ms"] / ref["step_ms"]
            row["speedup_vs_ref"] = ref["step_ms"] / row["step_ms"]
            row["token_ratio"] = tokens / ref["tokens_per_frame"]
            rows.append(row)
            print(f"views {views} ctx {ctx:>2} | {tokens:>4} tok/frame | {r['step_ms']:7.2f} ms/step | "
                  f"KV {r['kv_cache_mb']:7.1f} MB | {row['speedup_vs_ref']:.2f}x vs full", flush=True)

    print(f"\nreference: views {ref['views']}, ctx {ref['ctx_frames']}, {ref['step_ms']:.2f} ms/step")
    print("A candidate-level self-draft at a reduced token budget costs `draft + M/N` of the full target.")
    for row in rows:
        if row["cost_vs_ref"] >= 1.0:
            continue
        m = break_even_m(row["cost_vs_ref"], a.candidates)
        tag = f"M < {m} of {a.candidates}" if m else "never saves"
        print(f"  views {row['views']} ctx {row['ctx_frames']}: draft costs {row['cost_vs_ref']:.2f} -> {tag}")

    print("\nFor comparison, on the precision axis: int8+SmoothQuant 1.19x and +SageAttention 1.30x end to end\n"
          "at 1B (Multy), and FP8 1.07x fused (experiments/fp8_linear.py). A token-count speedup above those\n"
          "means tokens are the better lever; below them, they are not, and this proposal should be dropped.")

    out = {"size": a.model_size, "samples": a.samples, "horizon": a.horizon, "per_view_patches": per_view,
           "candidates": a.candidates, "rows": rows}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
