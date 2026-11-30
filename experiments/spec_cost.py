# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Is one parallel K-frame predictor pass cheaper than K sequential KV-cached steps? (no simulator, no data)

Speculative decoding only pays off if the target model can verify K drafted frames in one pass for much less than
K of its own sequential steps. This measures both sides on planner-shaped random inputs (speed does not depend on
the feature values), per model size and batch size:

  * sequential: a KV-cached rollout as the planner runs it (experiments/fast_planner.py step), one real frame in
    the cache and one as input, timed per step, both the whole step and the predictor forward alone;
  * parallel: one uncached frame-causal forward over T frames (the teacher-forced pass that
    scripts/evals/eval_droid_holdout.py uses), for T = 1..max. With one cached context frame, verifying K drafted
    frames today costs a forward over T = K + 1 frames; a cached multi-frame verify, which the predictor does not
    support yet, could not cost less than a forward over T = K frames.

Sequential and parallel timings alternate inside each repetition so that other jobs on the GPU affect both alike;
medians and minima are saved, with the other processes on the GPU.

    python -m experiments.spec_cost run --models-dir models --sizes 22m 50m 100m 300m 1b --out results/spec_cost/cost.json
    python -m experiments.spec_cost report results/spec_cost/cost.json
"""

import argparse
import gc
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def gpu_neighbours():
    """Other compute processes on the GPU and its utilisation, to judge how clean a timing is."""
    import os
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
    except Exception as e:  # noqa: BLE001  (best effort: timings are still valid without it)
        return {"error": repr(e)}
    others = [a for a in apps if a and int(a.split(",")[0]) != os.getpid()]
    return {"other_processes": len(others), "other_mb": sum(int(a.split(",")[1]) for a in others),
            "gpu_util_percent": int(util)}


class ForwardTimer:
    """Stands in for wm.forward and records the synchronized time of each call."""

    def __init__(self, wm):
        self.forward, self.times = wm.forward, []

    def __call__(self, *args, **kwargs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = self.forward(*args, **kwargs)
        torch.cuda.synchronize()
        self.times.append(time.perf_counter() - t)
        return out


def sequential(wm, state, actions, timer):
    """One KV-cached rollout; seconds per step for the whole step and for the predictor forward alone, and the KV
    cache size. `state` must not be referenced elsewhere: the planner keeps its base state alive across batches,
    which duplicates the cache once it wraps; here the rollout owns it so that large predictors fit beside the
    other jobs on the GPU. The timed work is the same."""
    hist, steps = state, []
    del state
    timer.times = []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for h in range(actions.shape[1]):
            torch.cuda.synchronize()
            t = time.perf_counter()
            _, hist = wm.step(actions[:, h:h + 1], hist, no_grad=True, device="cuda", use_cache=True)
            torch.cuda.synchronize()
            steps.append(time.perf_counter() - t)
    kv = sum(t.numel() * t.element_size() for t in hist.cache.keys + hist.cache.values) / 2**20
    return steps, list(timer.times), kv


def parallel_inputs(wm, batch, frames, views=2, embodiment_id=2, proprio_dim=7, seed=2):
    """Inputs of one uncached forward over `frames` frames, prepared as experiments/fast_planner.py prepares a step."""
    from app.robo_jepa.embodiment_preprocessing import (get_action_preprocessor, get_state_preprocessor,
                                                        resolve_embodiment_name)
    g = torch.Generator().manual_seed(seed)
    tm = wm.transition_model
    feats = torch.randn(batch, frames, views, tm.grid_height, tm.grid_width, 1664, generator=g)
    actions = torch.randn(batch, frames, 7, generator=g) * 0.05
    poses = torch.randn(batch, frames, proprio_dim, generator=g) * 0.1
    emb = torch.full((batch, 1), embodiment_id)
    name = resolve_embodiment_name(emb, getattr(wm.model, "embodiment_list", None))
    actions = get_action_preprocessor(name)(actions, wm.model.action_dim)
    poses = get_state_preprocessor(name)(poses, wm.model.state_dim)
    view_map = torch.tensor([[0, 2][:views]]).repeat(batch, 1)
    return dict(video_features=feats.to("cuda"), actions=actions.to("cuda"), states=poses.to("cuda"),
                view_map=view_map.to("cuda"), embodiment_ids=emb.to("cuda"))


def parallel(wm, inputs, frames):
    """One uncached frame-causal forward over the first `frames` frames; seconds."""
    with torch.amp.autocast("cuda", dtype=torch.float16):
        torch.cuda.synchronize()
        t = time.perf_counter()
        wm.forward(inputs["video_features"][:, :frames], inputs["actions"][:, :frames],
                   states=inputs["states"][:, :frames], view_map=inputs["view_map"],
                   embodiment_ids=inputs["embodiment_ids"], use_cache=False, cache=None)
        torch.cuda.synchronize()
    return time.perf_counter() - t


def measure(wm, batch, steps, max_frames, iters, warmup=2):
    from .bench import planner_state
    actions = torch.randn(batch, steps, 7, generator=torch.Generator().manual_seed(1)) * 0.05
    actions[..., 3:] = 0
    timer = ForwardTimer(wm)
    raw_forward = wm.forward
    row = {"batch": batch, "before": gpu_neighbours(), "oom_frames": []}

    def seq():  # as the planner after the first decision: 1 frame in the cache, 1 as input
        wm.forward = timer
        try:
            return sequential(wm, planner_state(wm, batch, ctx_frames=2), actions, timer)
        finally:
            wm.forward = raw_forward

    for _ in range(warmup):
        seq()
    torch.cuda.reset_peak_memory_stats()
    seq()
    row["seq_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    inputs = parallel_inputs(wm, batch, max_frames)
    frames_ok, peak = list(range(1, max_frames + 1)), {}
    for frames in list(frames_ok):  # warm-up; also finds the largest pass that fits and its peak memory
        try:
            torch.cuda.reset_peak_memory_stats()
            parallel(wm, inputs, frames)
            parallel(wm, inputs, frames)
            peak[frames] = torch.cuda.max_memory_allocated() / 2**20
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            row["oom_frames"] = [f for f in frames_ok if f >= frames]
            frames_ok = [f for f in frames_ok if f < frames]
            break
    seq_step, seq_fwd, par, kv = [], [], {f: [] for f in frames_ok}, 0.0
    for _ in range(iters):
        s, f, kv = seq()
        seq_step.append(s)
        seq_fwd.append(f)
        for frames in frames_ok:
            par[frames].append(parallel(wm, inputs, frames))
    row.update({
        "step_ms": [statistics.median(x[h] for x in seq_step) * 1e3 for h in range(steps)],
        "step_ms_min": [min(x[h] for x in seq_step) * 1e3 for h in range(steps)],
        "forward_ms": [statistics.median(x[h] for x in seq_fwd) * 1e3 for h in range(steps)],
        "forward_ms_min": [min(x[h] for x in seq_fwd) * 1e3 for h in range(steps)],
        "parallel_ms": {str(f): statistics.median(v) * 1e3 for f, v in par.items()},
        "parallel_ms_min": {str(f): min(v) * 1e3 for f, v in par.items()},
        "parallel_peak_mb": {str(f): m for f, m in peak.items()},
        "kv_cache_mb": kv,
    })
    row["after"] = gpu_neighbours()
    del inputs
    return row


def run(a):
    from . import fast_planner
    from .bench import load
    from .runner import STEPS
    fast_planner.apply()
    torch.set_grad_enabled(False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "steps": a.steps,
              "max_frames": a.max_frames, "iters": a.iters, "quant": a.quant, "rows": []}
    if a.out.exists() and a.resume:
        result = json.loads(a.out.read_text())
        result["rows"] = [r for r in result["rows"] if "step_ms" in r]  # measure again what ran out of memory
    done = {(r["size"], r["batch"]) for r in result["rows"]}
    for size in a.sizes:
        if all((size, b) in done for b in a.batches):
            continue
        model_dir = (a.models_dir / f"wm-scaling-{size}-norms").expanduser().resolve()
        calib = ROOT / "experiments" / "calib" / f"droid_{size}.pt"
        wm, _ = load(model_dir, f"cooldown_{size}_{STEPS[size]}.pth.tar", a.quant, False, a.smooth_alpha, calib)
        params = sum(p.numel() for p in wm.transition_model.parameters())
        for batch in a.batches:
            if (size, batch) in done:
                continue
            print(f"== {size} batch {batch}", flush=True)
            try:
                row = measure(wm, batch, a.steps, a.max_frames, a.iters)
            except torch.OutOfMemoryError as e:
                print(f"   out of memory: {str(e)[:160]}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                row = {"batch": batch, "oom": True}
            row.update(size=size, parameters=params)
            result["rows"].append(row)
            a.out.write_text(json.dumps(result, indent=2))
            if "step_ms" in row:
                par = row["parallel_ms"]
                print(f"   step {statistics.mean(row['step_ms']):.1f} ms (forward {statistics.mean(row['forward_ms']):.1f}) | "
                      + " ".join(f"T{f}:{par[f]:.0f}" for f in par) + f" ms | oom at T>={row['oom_frames'][:1]}",
                      flush=True)
        del wm
        gc.collect()
        torch.cuda.empty_cache()
    print(f"wrote {a.out}")


# ---------------------------------------------------------------------------------------------------------------
# Analysis


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def analyse(result, stat="median"):
    """Derived quantities per (size, batch). K sequential steps start from one cached frame, so their cost is the
    sum of the first K step times. `ideal` verifies K frames with a forward over K frames (a lower bound for a
    cached verify); `today` needs K + 1 frames because the cached context frame is processed again."""
    suffix = "" if stat == "median" else "_min"
    out = {}
    for r in result["rows"]:
        if "step_ms" not in r:
            continue
        fwd, par = r["forward_ms" + suffix], {int(k): v for k, v in r["parallel_ms" + suffix].items()}
        entry = {"forward_ms": fwd, "parallel_ms": par, "step_ms": r["step_ms" + suffix], "ratio_ideal": {},
                 "ratio_today": {}, "peak_mb": {int(k): v for k, v in r["parallel_peak_mb"].items()}}
        for k in range(1, len(fwd) + 1):
            seq = sum(fwd[:k])
            if k in par:
                entry["ratio_ideal"][k] = par[k] / seq
            if k + 1 in par:
                entry["ratio_today"][k] = par[k + 1] / seq
        out[(r["size"], r["batch"])] = entry
    return out


def best_case_speedup(an, draft, target, batch, k, mode):
    """Speedup of draft-verify over the target's own rollout if every drafted frame is accepted: K target steps
    against K draft steps plus one target verify pass. No acceptance rate can do better than this."""
    d, t = an.get((draft, batch)), an.get((target, batch))
    frames = k if mode == "ideal" else k + 1
    if not d or not t or frames not in t["parallel_ms"] or k > len(t["forward_ms"]):
        return None
    return sum(t["forward_ms"][:k]) / (sum(d["forward_ms"][:k]) + t["parallel_ms"][frames])


def report(a):
    result = json.loads(a.json.read_text())
    order = ["22m", "50m", "100m", "300m", "1b", "2b"]
    sizes = sorted({r["size"] for r in result["rows"]}, key=order.index)
    batches = sorted({r["batch"] for r in result["rows"]})
    ks = [k for k in a.ks if k <= result["steps"]]
    lines = [f"# Cost of parallel verification vs sequential steps", "",
             f"{result['gpu']} · torch {result['torch']} · predictor variant `{result['quant']}` · "
             f"{result['iters']} repetitions · times are the predictor forward only", ""]
    busy = [r for r in result["rows"] if r.get("before", {}).get("other_processes")]
    if busy:
        utils = [r["before"].get("gpu_util_percent", 0) for r in busy]
        lines += [f"> **Shared GPU:** {len(busy)} of {len(result['rows'])} measurements ran with another process on "
                  f"the GPU (its utilisation before the measurement: {min(utils)}–{max(utils)}%). Ratios are more "
                  f"reliable than absolute times; the best-of-{result['iters']} table is the less disturbed one.", ""]
    for stat in ("median", "min"):
        an = analyse(result, stat)
        label = "median" if stat == "median" else f"best of {result['iters']}"
        lines += [f"## Sequential step ({label}), ms per predictor forward, mean over the {result['steps']} steps", "",
                  table(["model"] + [f"batch {b}" for b in batches],
                        [[s] + [f"{sum(an[(s, b)]['forward_ms']) / len(an[(s, b)]['forward_ms']):.1f}"
                                if (s, b) in an else "–" for b in batches] for s in sizes]), ""]
        lines += [f"## Parallel pass over K frames ÷ K sequential steps ({label})", "",
                  "Below 1: the parallel pass is cheaper than the steps it replaces. `ideal` is a forward over K "
                  "frames (lower bound for a cached verify); `today` is K + 1 frames (what the code supports).", ""]
        for mode in ("ideal", "today"):
            rows = []
            for s in sizes:
                for b in batches:
                    e = an.get((s, b))
                    if e:
                        rows.append([s, b] + [f"{e['ratio_' + mode][k]:.2f}" if k in e["ratio_" + mode] else "oom"
                                              for k in ks])
            lines += [f"**{mode}**", "", table(["model", "batch"] + [f"K={k}" for k in ks], rows), ""]
        lines += [f"## Best-case speedup of frame-level draft–verify ({label})", "",
                  "Every drafted frame accepted: K target steps ÷ (K draft steps + one target verify pass). "
                  "Real speedups are lower. Above 1 means spec dec can win at that setting.", ""]
        for mode in ("ideal", "today"):
            rows = []
            for target in [s for s in sizes if s in ("100m", "300m", "1b", "2b")]:
                for draft in [s for s in sizes if order.index(s) < order.index(target)]:
                    for b in batches:
                        cells = [best_case_speedup(an, draft, target, b, k, mode) for k in ks]
                        if any(c is not None for c in cells):
                            rows.append([f"{draft} → {target}", b] + [f"{c:.2f}" if c else "oom" for c in cells])
            lines += [f"**{mode}**", "", table(["draft → target", "batch"] + [f"K={k}" for k in ks], rows), ""]
    an = analyse(result, "median")
    lines += ["## Draft cost as a fraction of the target's (median, whole rollout)", "",
              table(["draft → target"] + [f"batch {b}" for b in batches],
                    [[f"{d} → {t}"] + [f"{sum(an[(d, b)]['forward_ms']) / sum(an[(t, b)]['forward_ms']):.2f}"
                                       if (d, b) in an and (t, b) in an else "–" for b in batches]
                     for t in sizes for d in sizes if order.index(d) < order.index(t)]), "",
              "## Peak GPU memory of the parallel pass, MB", "",
              table(["model", "batch"] + [f"T={k}" for k in ks],
                    [[s, b] + [f"{an[(s, b)]['peak_mb'][k]:.0f}" if k in an[(s, b)]["peak_mb"] else "oom" for k in ks]
                     for s in sizes for b in batches if (s, b) in an]), ""]
    out = a.json.with_suffix(".md")
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models-dir", type=Path, default=Path("models"))
    r.add_argument("--sizes", nargs="+", default=["22m", "50m", "100m", "300m", "1b"])
    r.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    r.add_argument("--steps", type=int, default=10, help="sequential rollout length (planner: horizon 5 x repeat 2)")
    r.add_argument("--max-frames", type=int, default=11, help="largest parallel pass, in frames")
    r.add_argument("--iters", type=int, default=9)
    r.add_argument("--quant", default="none", help="predictor variant, as in `run --quant`")
    r.add_argument("--smooth-alpha", type=float, default=0.7)
    r.add_argument("--resume", action="store_true", help="keep finished (size, batch) rows of an existing --out")
    r.add_argument("--out", type=Path, required=True)
    rep = sub.add_parser("report")
    rep.add_argument("json", type=Path)
    rep.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 10])
    a = p.parse_args()
    run(a) if a.command == "run" else report(a)


if __name__ == "__main__":
    main()
