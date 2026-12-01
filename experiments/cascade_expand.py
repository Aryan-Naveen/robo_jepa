# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Spend a cheap draft on a WIDER SEARCH instead of on less time.

`experiments/cascade.py` and `experiments/cascade_planner.py` (Multy) both run the cascade at a fixed N: the draft
scores the same N candidates the target would have scored, the target re-scores the top M, and the saving comes
out as time. `experiments/runner.py` even validates `--rescore < --samples`, so the fixed-N shape is baked in.

That shape cannot win here. A cascade costs `draft + M/N` of the target, so the best possible speedup is
1 / (draft + M/N): at M = 16 of 64 no draft, however free, beats 4x, and any draft costing more than 0.3 cannot
beat 1.5x (`reports/tokencost/` measures the same ceiling from the other side). Michal's report reaches the same
place empirically and recommends not presenting a small-draft cascade as a speedup.

Multy described a different use in Slack, which neither implementation has: let the draft propose *more*
candidates and have the target re-score a larger pool, so the saving buys search breadth at constant time. That
is the question here. With a 22M draft at 0.07 of the target and M = 16, equal cost buys about 685 candidates
instead of 64.

Why it might fail, stated up front: this is best-of-n selection under a noisy proxy, so the gain is throttled by
the draft/target rank correlation, which Michal measures at 0.80 on DROID clips, 0.43-0.56 on converged
populations and 0.26 inside the simulator. Widening the pool while the proxy stays noisy eventually selects for
the draft's noise instead of the target's objective, so the quality/N' curve should bend back down.

Nothing in experiments/cascade.py is modified; this composes its Problem, Scorer, cascade_scorer and cem.

Arms per problem, all from the same seed and the same sampler:
  * `target N`            -- the baseline the cascade has to beat
  * `cascade kN -> M`     -- the draft scores k*N, the target re-scores its top M
  * `target kN` (--oracle) -- what the target alone would reach at that width, bounding how much of the available
                              gain the cascade's filtering actually captures

    python -m experiments.cascade_expand --draft 22m --target 1b --models-dir models \
        --holdout-data /path/to/droid --expand 1 2 4 8 16 --rescore 16 --out results/cascade_expand/22m_1b.json
"""

import argparse
import copy
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def judge_plan(target_scorer, plan):
    """The target's own score for one plan: the number every arm is compared on."""
    return float(target_scorer(plan[None])[0])


def arms(a):
    """(label, expand factor, rescore M or None for target-only)."""
    out = [("target N", 1, None)]
    for k in a.expand:
        if k == 1 and not a.keep_trivial:
            continue
        for m in a.rescore:
            out.append((f"cascade {k}N -> M={m}", k, m))
        if a.oracle:
            out.append((f"target {k}N", k, None))
    return out


def run_problem(draft, target, problem, a, seed):
    from .cascade import Scorer, cascade_scorer, cem, timed
    D = Scorer(draft, problem, a.batch_size, a.action_repeat)
    T = Scorer(target, problem, a.batch_size, a.action_repeat)
    gt = judge_plan(T, problem.gt_plan)
    rows = []
    for label, k, m in arms(a):
        ak = copy.copy(a)
        ak.samples = k * a.samples
        if m is not None and m <= a.elites:
            continue                                  # elites must come from the re-scored set
        fn = cascade_scorer(D, T, m) if m is not None else (lambda pl: (T(pl), None))
        d0, t0 = D.calls, T.calls
        plan, secs = timed(lambda: cem(fn, ak, seed))
        disp = float((plan[:, :3].sum(0) - problem.gt_plan[:, :3].sum(0)).norm())
        rows.append({"arm": label, "expand": k, "rescore": m, "n_candidates": ak.samples,
                     "target_l1": -judge_plan(T, plan), "gt_target_l1": -gt, "disp_err_m": disp,
                     "plan_s": secs, "draft_calls": D.calls - d0, "target_calls": T.calls - t0})
        print(f"    {label:<22} L1 {rows[-1]['target_l1']:.4f}  disp {disp:.3f} m  {secs:.1f}s", flush=True)
    del D, T
    problem.release()
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def aggregate(rows):
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    out = []
    for arm, rs in by.items():
        out.append({"arm": arm, "expand": rs[0]["expand"], "rescore": rs[0]["rescore"],
                    "n_candidates": rs[0]["n_candidates"], "clips": len(rs),
                    "target_l1": float(np.mean([r["target_l1"] for r in rs])),
                    "target_l1_sem": float(np.std([r["target_l1"] for r in rs]) / max(1, len(rs) ** 0.5)),
                    "disp_err_m": float(np.mean([r["disp_err_m"] for r in rs])),
                    "plan_s": float(np.mean([r["plan_s"] for r in rs]))})
    return out


def report(agg, a):
    base = next((r for r in agg if r["arm"] == "target N"), None)
    lines = [f"Draft {a.draft} -> target {a.target}; N = {a.samples}, {a.elites} elites, {a.cem_iters} CEM "
             f"iterations, horizon {a.horizon}; {agg[0]['clips']} DROID clips.", "",
             "| arm | candidates | plan L1 (lower better) | +/- sem | displacement m | s/decision | vs baseline |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(agg, key=lambda x: (x["expand"], x["rescore"] or 0)):
        rel = "" if base is None else f"{(base['target_l1'] - r['target_l1']) / base['target_l1'] * 100:+.1f}%"
        tim = "" if base is None else f" ({r['plan_s'] / base['plan_s']:.2f}x time)"
        lines.append(f"| {r['arm']} | {r['n_candidates']} | {r['target_l1']:.4f} | {r['target_l1_sem']:.4f} | "
                     f"{r['disp_err_m']:.3f} | {r['plan_s']:.1f} | {rel}{tim} |")
    if base is not None:
        afford = [r for r in agg if r["plan_s"] <= base["plan_s"] * 1.05 and r["arm"] != "target N"]
        lines += ["", "**At or under the baseline's wall-clock:**"]
        if afford:
            best = min(afford, key=lambda r: r["target_l1"])
            gain = (base["target_l1"] - best["target_l1"]) / base["target_l1"] * 100
            lines.append(f"- best affordable arm: `{best['arm']}` at {best['plan_s']:.1f}s "
                         f"({best['plan_s'] / base['plan_s']:.2f}x), plan L1 {best['target_l1']:.4f} vs "
                         f"{base['target_l1']:.4f}, {gain:+.1f}%.")
            if gain <= 0:
                lines.append("- **No expansion beats the baseline at equal cost: the cascade loses in this "
                             "framing too.**")
        else:
            lines.append("- none: every expansion arm cost more than the baseline, so the comparison is not "
                         "equal-cost and the table above should be read as quality vs time only.")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", default="22m")
    p.add_argument("--target", default="1b")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--holdout-data", type=Path, required=True)
    p.add_argument("--clip-pool", type=int, default=256)
    p.add_argument("--clip-seed", type=int, default=2026)
    p.add_argument("--n-clips", type=int, default=8)
    p.add_argument("--ctx-frames", type=int, default=2)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--action-repeat", type=int, default=1)
    p.add_argument("--samples", type=int, default=64, help="N, the baseline candidate count")
    p.add_argument("--elites", type=int, default=4)
    p.add_argument("--cem-iters", type=int, default=10)
    p.add_argument("--expand", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--rescore", type=int, nargs="+", default=[16])
    p.add_argument("--oracle", action="store_true", help="also run target-only at each expanded width")
    p.add_argument("--keep-trivial", action="store_true", help="keep expand=1 arms")
    p.add_argument("--maxnorm", type=float, default=0.1)
    p.add_argument("--robot-init-std", type=float, default=0.1)
    p.add_argument("--momentum-mean", type=float, default=0.15)
    p.add_argument("--momentum-std", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from . import fast_planner
    from .bench import holdout_clips
    from .cascade import Problem, load_encoder, load_model
    from .runner import STEPS
    fast_planner.apply()
    torch.set_grad_enabled(False)

    clips = holdout_clips(str(a.holdout_data), lambda: load_encoder(a, STEPS), a.clip_pool, a.clip_seed)[:a.n_clips]
    need = a.ctx_frames + a.horizon
    if clips[0]["features"].shape[1] < need:
        raise ValueError(f"clips have {clips[0]['features'].shape[1]} frames, need {need}")
    print(f"loading draft {a.draft} and target {a.target}", flush=True)
    draft, target = load_model(a.models_dir, a.draft, STEPS), load_model(a.models_dir, a.target, STEPS)

    rows = []
    for ci, clip in enumerate(clips):
        print(f"  clip {ci + 1}/{len(clips)}", flush=True)
        rows += run_problem(draft, target, Problem(clip, a.ctx_frames, a.horizon), a, a.seed * 100003 + ci)
    agg = aggregate(rows)
    text = report(agg, a)
    print("\n" + text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                     "device": torch.cuda.get_device_name(),
                                     "per_problem": rows, "aggregate": agg}, indent=2))
        a.out.with_suffix(".md").write_text(text + "\n")
        print(f"\nwrote {a.out} and {a.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
