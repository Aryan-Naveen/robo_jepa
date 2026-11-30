# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Does a small predictor rank planning candidates like a large one? Speculative-decoding fidelity on real latents.

Without the simulator: each problem is a real DROID holdout clip (REAL lab, "setup room", encoded once by the frozen
encoder, as scripts/evals/eval_droid_holdout.py selects them). Two real frames are the context, the real frame
`s` steps later is the goal, and N candidate action sequences are scored the way the planner scores them (mean
absolute difference between the predicted frame and the goal, per view). Candidate 0 is the recorded action
sequence; the first half of the rest perturbs its translation slightly (a converged CEM population), the second half
replaces the translation with a draw from a wide ball (an early CEM population).

Every model rolls out every candidate with the planner's KV-cached step. From those rollouts:

  * draft-only and candidate-level speculation: rank agreement between models (Spearman, how many of the target's
    elites the draft keeps in its top M, regret of the plan chosen);
  * frame-level draft-verify and parallel refinement: the target scores the draft's frames in one teacher-forced
    pass (`experiments/spec_rollout.py`), which gives the per-frame error an acceptance threshold would see, and
    the plan ranking after one or two such passes;
  * quantized targets: list a model as `1b:w8a8_smooth+sage` and it is compared like any other.

    python -m experiments.spec_fidelity run --models-dir models --data /data/droid --out results/spec_fidelity
    python -m experiments.spec_fidelity report results/spec_fidelity
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ELITES = 4  # CEM elites at N = 64 in the runner


def parse_model(spec):
    size, _, variant = spec.partition(":")
    quant, _, attn = (variant or "fp16").partition("+")
    if attn not in ("", "sage"):
        raise ValueError(f"bad model {spec!r}: use <size>[:<quant>[+sage]]")
    return size, quant, attn == "sage"


def load_models(specs, models_dir, smooth_alpha):
    from .bench import load
    from .runner import STEPS
    models = {}
    for spec in specs:
        size, quant, sage = parse_model(spec)
        calib = ROOT / "experiments" / "calib" / f"droid_{size}.pt"
        wm, _ = load((models_dir / f"wm-scaling-{size}-norms").resolve(), f"cooldown_{size}_{STEPS[size]}.pth.tar",
                     quant, False, smooth_alpha, calib)
        models[spec] = {"wm": wm, "sage": sage}
        share_masks(models)
        print(f"loaded {spec}: {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
    return models


def share_masks(models):
    """Every predictor pre-builds the same frame-causal attention masks on the GPU (about 0.5 GB): they depend on the
    token grid and the attention window, which all released sizes share. Keep one copy."""
    tms = [m["wm"].transition_model for m in models.values()]
    for tm in tms[1:]:
        if tm.attn_mask_cache is not tms[0].attn_mask_cache and tm.attn_mask_cache.keys() == tms[0].attn_mask_cache.keys():
            tm.attn_mask_cache, tm.attn_mask = tms[0].attn_mask_cache, tms[0].attn_mask
    torch.cuda.empty_cache()


def prepare_index(data):
    """scripts/data_processing/convert_droid.py writes dataset_index.csv with a `path` column only, but the holdout
    filter looks episodes up by a `metadata` column (the episode directory). Add it if it is missing."""
    import pandas as pd
    index = pd.read_csv(data / "dataset_index.csv")
    if "metadata" not in index.columns:
        index["metadata"] = index["path"]
        index.to_csv(data / "dataset_index.csv", index=False)
        print(f"added the metadata column to {data / 'dataset_index.csv'} ({len(index)} episodes)", flush=True)


def get_clips(a):
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    from .bench import holdout_clips, load
    from .runner import STEPS
    cache = a.data.resolve().parent / f"droid_holdout_clips_n{a.n_clips}_s{a.clip_seed}.pt"
    if not cache.exists():
        prepare_index(a.data)
        # the loader takes per-episode lock files under a hard-coded /tmp; keep them in this job's temp directory
        import app.robo_jepa.datasets.robot_video_dataset as rvd
        lock = rvd.FileLock
        rvd.FileLock = lambda path, *args, **kw: lock(os.path.join(tempfile.gettempdir(), os.path.basename(path)),
                                                      *args, **kw)
    size = a.encoder_from
    model_dir = (a.models_dir / f"wm-scaling-{size}-norms").resolve()
    weights = f"cooldown_{size}_{STEPS[size]}.pth.tar"
    return holdout_clips(str(a.data), lambda: load(model_dir, weights, "none", False, None, None, True)[0],
                         a.n_clips, a.clip_seed)


def ball(n, steps, radius, g):
    """Translations drawn as mpc_utils.cem draws them (radius uniform in [0, radius], two random angles)."""
    r = torch.rand(n, steps, generator=g) * radius
    th1, th2 = (torch.rand(n, steps, generator=g) * 2 * math.pi for _ in range(2))
    return torch.stack([r * th1.cos() * th2.cos(), r * th1.cos() * th2.sin(), r * th1.sin()], dim=-1)


def candidates(true_actions, n, narrow, broad, g):
    """[n, H, A] action sequences and their kind (0 recorded, 1 narrow, 2 broad). Rotation and gripper deltas are
    the recorded ones for every candidate: the planner runs translation-only."""
    steps = true_actions.shape[0]
    cand = true_actions[None].repeat(n, 1, 1)
    half = n // 2
    cand[1:half, :, :3] += ball(half - 1, steps, narrow, g)
    cand[half:, :, :3] = ball(n - half, steps, broad, g)
    kind = torch.tensor([0] + [1] * (half - 1) + [2] * (n - half))
    return cand, kind


def problem(clip, start, horizon, layernorm):
    feats = clip["features"].to("cuda").float()
    if layernorm:
        feats = F.layer_norm(feats, (feats.size(-1),))
    action, state = clip["action"].float(), clip["state"].float()
    valid = int(clip["padding_mask"].sum())
    if valid < start + horizon + 2 or action.shape[1] < start + horizon + 1 or state.shape[1] < start + 2:
        return None
    return {"f0": feats[:, start:start + 1], "f1": feats[:, start + 1:start + 2], "feats": feats,
            "p0": state[:, start:start + 1].to("cuda"), "p1": state[:, start + 1:start + 2].to("cuda"),
            "warm_action": action[:, start:start + 1].to("cuda"),
            "true_actions": action[0, start + 1:start + 1 + horizon], "view_map": clip["view_list"].to("cuda")}


@torch.no_grad()
def run_problem(models, pr, cand, a, emb, extras, selfcheck=False):
    from . import sage_attn
    from .spec_rollout import ar_rollout, goal_cost, halving, rel_l1, teacher_forced, warm_state
    n, horizon = cand.shape[:2]
    cand_gpu = cand.to("cuda")
    goals = {s: pr["feats"][:, pr["start"] + 1 + s] for s in a.score_steps}
    out = {"cost": {}, "cost_view": {}, "seconds": {}, "err_ar": {}, "verify": {}}
    frames, poses = {}, None
    for name, m in models.items():
        wm = m["wm"]
        sage_attn.apply() if m["sage"] else sage_attn.remove()
        base = warm_state(wm, pr["f0"], pr["f1"], pr["p0"], pr["p1"], pr["warm_action"], pr["view_map"], emb)

        def rollout(sl):
            f, p, s, _ = ar_rollout(wm, base.repeat(sl.stop - sl.start), cand_gpu[sl])
            return f.to(torch.float16), p, s
        fr, ps, secs = [], [], 0.0
        for i in range(0, n, a.batch_size):  # a smaller chunk if the KV cache of a batch does not fit
            res, m["chunk"] = halving(lambda sl: rollout(slice(i + sl.start, i + sl.stop)),
                                      min(a.batch_size, n - i), m.get("chunk"))
            fr += [r[0] for r in res]
            ps += [r[1] for r in res]
            secs += sum(r[2] for r in res)
        del base
        fr = torch.cat(fr)
        cost = [goal_cost(fr[:, s - 1], goals[s]) for s in a.score_steps]
        out["cost"][name] = torch.stack([c[0] for c in cost], 1).cpu()  # [N, S]
        out["cost_view"][name] = torch.stack([c[1] for c in cost], 1).cpu()  # [N, S, V]
        out["seconds"][name] = secs
        out.setdefault("chunk", {})[name] = m["chunk"]
        frames[name] = fr.cpu()
        if poses is None:
            poses = torch.cat(ps)
        del fr
    sage_attn.remove()
    for target in a.targets:
        for draft in models:
            if draft != target:
                out["err_ar"][f"{draft}>{target}"] = torch.cat([
                    rel_l1(frames[draft][i:i + a.batch_size].to("cuda"), frames[target][i:i + a.batch_size].to("cuda"))
                    for i in range(0, n, a.batch_size)]).cpu()

    def verify(target, inputs_frames):
        """The target's teacher-forced predictions for all candidates, given the frames fed at steps 2..H."""
        wm, preds, secs, chunk = models[target]["wm"], [], 0.0, a.batch_size
        for i in range(0, n, a.batch_size):
            d = inputs_frames[i:i + a.batch_size].to("cuda")
            inputs = torch.cat([pr["f1"].expand(d.shape[0], -1, -1, -1, -1, -1).to(d.dtype), d[:, :horizon - 1]], 1)
            acts, ps = cand_gpu[i:i + a.batch_size], poses[i:i + a.batch_size]

            def run(sl):
                k = inputs[sl].shape[0]
                return teacher_forced(wm, pr["f0"], pr["p0"], pr["warm_action"], inputs[sl], ps[sl], acts[sl],
                                      pr["view_map"].expand(k, -1), emb.expand(k, -1))
            res, chunk = halving(run, d.shape[0])
            preds.append(torch.cat([r[0] for r in res]).to(torch.float16).cpu())
            secs += sum(r[1] for r in res)
        return torch.cat(preds), secs, chunk

    def frame_stats(z, target):
        cost = [goal_cost(z[:, s - 1].to("cuda"), goals[s]) for s in a.score_steps]
        return {"cost": torch.stack([c[0] for c in cost], 1).cpu(),
                "err_vs_ar": torch.cat([rel_l1(z[i:i + a.batch_size].to("cuda"),
                                               frames[target][i:i + a.batch_size].to("cuda"))
                                        for i in range(0, n, a.batch_size)]).cpu()}

    if extras:
        for pair in a.verify_pairs:
            draft, target = pair.split(">")
            z, secs, chunk = verify(target, frames[draft])
            v = {"seconds": secs, "chunk": chunk, **frame_stats(z, target),
                 # what an acceptance test sees: the draft's frame against the target's output at that position
                 "err": torch.cat([rel_l1(frames[draft][i:i + a.batch_size].to("cuda"), z[i:i + a.batch_size].to("cuda"))
                                   for i in range(0, n, a.batch_size)]).cpu()}
            if pair in a.refine2_pairs:
                z2, secs2, _ = verify(target, z)
                v["pass2"] = {"seconds": secs2, **frame_stats(z2, target)}
                del z2
            out["verify"][pair] = v
            del z
        if a.selfcheck and selfcheck:  # a model verifying its own rollout must reproduce it
            for target in a.targets:
                z, _, _ = verify(target, frames[target])
                out.setdefault("selfcheck", {})[target] = float(frame_stats(z, target)["err_vs_ar"].max())
                del z
    del frames
    return out


def run(a):
    from . import fast_planner
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    fast_planner.apply()
    torch.set_grad_enabled(False)
    (a.out / "problems").mkdir(parents=True, exist_ok=True)
    clips = get_clips(a)
    print(f"{len(clips)} clips", flush=True)
    names = list(dict.fromkeys(a.models + a.targets))
    models = load_models(names, a.models_dir, a.smooth_alpha)
    first = models[names[0]]["wm"]
    emb_list = list(first.model.embodiment_list)
    emb = torch.tensor([[emb_list.index("franka")]], device="cuda")
    horizon = max(a.score_steps)
    (a.out / "config.json").write_text(json.dumps(
        {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "models_loaded": names,
         "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "elites": ELITES}, indent=2))
    todo = [(c, s) for c in range(len(clips)) for s in a.starts][:a.max_problems]
    t0, done, checks = time.time(), 0, 0
    for idx, (c, start) in enumerate(todo):
        path = a.out / "problems" / f"p{idx:05d}.pt"
        if path.exists():
            continue
        pr = problem(clips[c], start, horizon, first.encoder_layernorm)
        if pr is None:
            torch.save({"skipped": True, "clip": clips[c]["id"], "start": start}, path)
            continue
        pr["start"] = start
        g = torch.Generator().manual_seed(a.seed * 100003 + idx)
        cand, kind = candidates(pr["true_actions"], a.candidates, a.narrow, a.broad, g)
        extras = a.verify_every > 0 and idx % a.verify_every == 0
        out = run_problem(models, pr, cand, a, emb, extras, selfcheck=extras and checks < 2)
        checks += int("selfcheck" in out)
        out.update(clip=clips[c]["id"], start=start, kind=kind, actions_xyz=cand[:, :, :3].clone(),
                   true_step_m=pr["true_actions"][:, :3].norm(dim=-1))
        torch.save(out, path)
        done += 1
        msg = " ".join(f"{k}:{v:.1f}s" for k, v in out["seconds"].items())
        if "selfcheck" in out:
            msg += " | selfcheck " + " ".join(f"{k}:{v:.4f}" for k, v in out["selfcheck"].items())
        print(f"[{idx + 1}/{len(todo)}] {clips[c]['id'][-40:]}@{start} {msg} | {(time.time() - t0) / done:.0f} s/problem",
              flush=True)
        del pr, out
        gc.collect()
    print("FIDELITY_DONE", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Analysis


def ranks(x):
    return x.argsort().argsort().float()


def spearman(x, y):
    rx, ry = ranks(x) - (len(x) - 1) / 2, ranks(y) - (len(y) - 1) / 2
    return float((rx * ry).sum() / (rx.norm() * ry.norm() + 1e-12))


def pair_metrics(cd, ct, xyz, kind, tops):
    """Agreement of a cheap cost `cd` with the reference cost `ct` over the candidates of one problem."""
    elites_t = ct.topk(ELITES, largest=False).indices
    order_d = cd.argsort()
    spread = float(ct.median() - ct.min()) + 1e-12
    m = {"spearman": spearman(cd, ct), "top1": float(order_d[0] == ct.argmin()),
         "regret": float(ct[order_d[0]] - ct.min()) / spread}
    for sub, name in ((kind <= 1, "narrow"), (kind == 2, "broad")):
        m[f"spearman_{name}"] = spearman(cd[sub], ct[sub])
    plan_t = xyz[elites_t, 0].mean(0)  # CEM executes the first action of the elite mean
    for top in tops:
        kept = order_d[:top]
        m[f"recall@{top}"] = float(torch.isin(elites_t, kept).float().mean())
        chosen = kept[ct[kept].topk(min(ELITES, top), largest=False).indices]  # target re-scores the kept ones
        m[f"plan_shift_cm@{top}"] = float((xyz[chosen, 0].mean(0) - plan_t).norm()) * 100
        m[f"regret@{top}"] = float(ct[kept].min() - ct.min()) / spread
    m["plan_shift_cm_draft_only"] = float((xyz[order_d[:ELITES], 0].mean(0) - plan_t).norm()) * 100
    return m


def mean_ci(values):
    t = torch.tensor(values, dtype=torch.float64)
    if len(t) == 0:
        return float("nan"), float("nan")
    half = 1.96 * float(t.std(unbiased=True)) / math.sqrt(len(t)) if len(t) > 1 else float("nan")
    return float(t.mean()), half


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def fmt(values, digits=2):
    m, h = mean_ci(values)
    return f"{m:.{digits}f} ± {h:.{digits}f}"


def report(a):
    cfg = json.loads((a.dir / "config.json").read_text())
    probs = [torch.load(p, weights_only=False) for p in sorted((a.dir / "problems").glob("p*.pt"))]
    probs = [p for p in probs if not p.get("skipped")]
    if not probs:
        raise SystemExit("no finished problems yet")
    steps, tops, n = cfg["score_steps"], [t for t in (4, 8, 16, 32) if t <= cfg["candidates"]], cfg["candidates"]
    models, targets = list(probs[0]["cost"]), cfg["targets"]
    summary = {"problems": len(probs), "pairs": {}, "verify": {}, "seconds": {}}
    lines = ["# Speculative-decoding fidelity on DROID holdout latents", "",
             f"{len(probs)} problems · {n} candidates each (1 recorded, {n // 2 - 1} within {cfg['narrow'] * 100:.0f} cm "
             f"of it, {n - n // 2} drawn from a {cfg['broad'] * 100:.0f} cm ball) · elites = {ELITES} · {cfg['gpu']} · "
             f"mean ± 95% CI over problems", "",
             f"Recorded motion per step: median {torch.cat([p['true_step_m'] for p in probs]).median() * 100:.1f} cm.", ""]
    secs = {m: mean_ci([p["seconds"][m] for p in probs])[0] for m in models}
    summary["seconds"] = secs
    lines += ["## Rollout time", "", f"Seconds to roll out all {n} candidates for {max(steps)} steps (shared GPU, "
              "indicative; see the cost benchmark for clean timings).", "",
              table(["model", "seconds", "relative to " + targets[0]],
                    [[m, f"{secs[m]:.2f}", f"{secs[m] / secs[targets[0]]:.2f}"] for m in models]), ""]
    for target in targets:
        for s_i, s in enumerate(steps):
            lines += [f"## Against {target}, goal {s} steps ahead", ""]
            rows = []
            for draft in models:
                if draft == target:
                    continue
                ms = [pair_metrics(p["cost"][draft][:, s_i], p["cost"][target][:, s_i], p["actions_xyz"], p["kind"], tops)
                      for p in probs]
                agg = {k: mean_ci([m[k] for m in ms]) for k in ms[0]}
                err = mean_ci([float(p["err_ar"][f"{draft}>{target}"][:, s - 1].mean()) for p in probs])
                summary["pairs"][f"{draft}>{target}@{s}"] = {**{k: v[0] for k, v in agg.items()}, "latent_err": err[0],
                                                             "cost_ratio": secs[draft] / secs[target],
                                                             "ci": {k: v[1] for k, v in agg.items()}}
                rows.append([draft, f"{secs[draft] / secs[target]:.2f}", f"{err[0]:.3f}",
                             fmt([m["spearman"] for m in ms]), fmt([m["spearman_narrow"] for m in ms]),
                             fmt([m["top1"] for m in ms])]
                            + [fmt([m[f"recall@{t}"] for m in ms]) for t in tops]
                            + [fmt([m["regret"] for m in ms])])
            lines += [table(["draft", "cost ÷ target", f"latent error at step {s}", "Spearman", "Spearman (narrow half)",
                             "same best plan"] + [f"elites kept, top {t}" for t in tops] + ["regret (draft only)"], rows),
                      "", "Candidate-level speculation: the draft scores all candidates, the target re-scores the "
                      "draft's top M. Plan shift is the distance between the first action CEM would execute and the "
                      "one from the target alone.", ""]
            rows = []
            for draft in models:
                if draft == target:
                    continue
                ms = [pair_metrics(p["cost"][draft][:, s_i], p["cost"][target][:, s_i], p["actions_xyz"], p["kind"], tops)
                      for p in probs]
                c = secs[draft] / secs[target]
                rows.append([draft, "draft only", f"{c:.2f}", "–", fmt([m["plan_shift_cm_draft_only"] for m in ms], 1),
                             fmt([m["regret"] for m in ms])])
                rows += [[draft, f"M = {t}", f"{c + t / n:.2f}", fmt([m[f"recall@{t}"] for m in ms]),
                          fmt([m[f"plan_shift_cm@{t}"] for m in ms], 1), fmt([m[f"regret@{t}"] for m in ms])]
                         for t in tops]
            lines += [table(["draft", "target re-scores", "cost ÷ target-only", "elites kept", "plan shift, cm", "regret"],
                            rows), ""]
    ver = [p for p in probs if p.get("verify")]
    if ver:
        lines += [f"## Frame-level verification ({len(ver)} problems)", "",
                  "The target scores the draft's frames in one teacher-forced pass. `error` is what an acceptance "
                  "threshold τ would compare: ‖draft − target output‖₁ / ‖target output‖₁ per frame.", ""]
        for pair in ver[0]["verify"]:
            draft, target = pair.split(">")
            err = torch.cat([p["verify"][pair]["err"] for p in ver])  # [problems * N, H]
            horizon = err.shape[1]
            qs = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
            taus = [float(t) for t in torch.quantile(err[:, 0].double(), qs.double())]
            vsecs = mean_ci([p["verify"][pair]["seconds"] for p in ver])[0]
            lines += [f"### {draft} drafted, {target} verifies", "",
                      f"One pass over all {horizon} frames for {n} candidates: {vsecs:.2f} s, against "
                      f"{secs[target]:.2f} s for the target's own rollout and {secs[draft]:.2f} s for the draft's "
                      f"(shared GPU).", "",
                      table(["step"] + [str(j + 1) for j in range(horizon)],
                            [["median error"] + [f"{float(err[:, j].median()):.3f}" for j in range(horizon)],
                             ["90th percentile"] + [f"{float(torch.quantile(err[:, j].double(), 0.9)):.3f}"
                                                    for j in range(horizon)]]), ""]
            rows, accept = [], []
            for q, tau in zip(qs.tolist(), taus):
                ok = (err <= tau).float()
                accept.append({"tau": tau, "quantile": round(q, 2), "whole": float(ok.cumprod(1)[:, -1].mean()),
                               **{f"K{k}": float(ok[:, :k].cumprod(1).sum(1).mean()) for k in (2, 4, 8) if k <= horizon}})
                rows.append([f"{tau:.3f}", f"{q:.0%}"] + [f"{accept[-1][f'K{k}']:.2f} of {k}"
                                                           for k in (2, 4, 8) if k <= horizon]
                            + [f"{accept[-1]['whole']:.0%}"])
            lines += ["Frames accepted per candidate in the first round (a batch advances by its minimum):", "",
                      table(["τ", "step-1 frames within τ"] + [f"K = {k}" for k in (2, 4, 8) if k <= horizon]
                            + ["whole rollout accepted"], rows), ""]
            rows, entry = [], {"tau_quantiles": dict(zip([str(q) for q in qs.tolist()], taus)), "seconds": vsecs,
                               "problems": len(ver), "accept": accept,
                               "err_median": [float(err[:, j].median()) for j in range(horizon)],
                               "err_p90": [float(torch.quantile(err[:, j].double(), 0.9)) for j in range(horizon)]}
            for label, key in (("draft only", None), ("1 target pass", "cost"), ("2 target passes", "pass2")):
                for s_i, s in enumerate(steps):
                    if key is None:
                        costs = [p["cost"][draft][:, s_i] for p in ver]
                        lat = [float(p["err_ar"][pair][:, s - 1].mean()) for p in ver]
                    elif key == "cost":
                        costs = [p["verify"][pair]["cost"][:, s_i] for p in ver]
                        lat = [float(p["verify"][pair]["err_vs_ar"][:, s - 1].mean()) for p in ver]
                    else:
                        if "pass2" not in ver[0]["verify"][pair]:
                            continue
                        costs = [p["verify"][pair]["pass2"]["cost"][:, s_i] for p in ver]
                        lat = [float(p["verify"][pair]["pass2"]["err_vs_ar"][:, s - 1].mean()) for p in ver]
                    ms = [pair_metrics(c, p["cost"][target][:, s_i], p["actions_xyz"], p["kind"], tops)
                          for c, p in zip(costs, ver)]
                    entry[f"{label}@{s}"] = {"latent_err": mean_ci(lat)[0],
                                             **{k: mean_ci([m[k] for m in ms])[0] for k in ms[0]},
                                             "ci": {k: mean_ci([m[k] for m in ms])[1] for k in ms[0]}}
                    rows.append([label, s, f"{mean_ci(lat)[0]:.3f}", fmt([m["spearman"] for m in ms]),
                                 fmt([m["top1"] for m in ms]), fmt([m[f"recall@{ELITES}"] for m in ms]),
                                 fmt([m["regret"] for m in ms])])
            summary["verify"][pair] = entry
            lines += ["Parallel refinement: plan quality against the target's own rollout.", "",
                      table(["frames from", "goal step", "latent error vs target rollout", "Spearman", "same best plan",
                             f"elites kept, top {ELITES}", "regret"], rows), ""]
        checks = [p["selfcheck"] for p in probs if "selfcheck" in p]
        if checks:
            worst = {k: max(c[k] for c in checks) for k in checks[0]}
            summary["selfcheck"] = worst
            lines += ["Self-check (a model verifying its own rollout must reproduce it; worst relative error): "
                      + ", ".join(f"{k} {v:.4f}" for k, v in worst.items()), ""]
    # Stacking: a draft pre-selects and a quantized target re-scores. The reference stays the full-precision target,
    # so "elites kept" is the share of its top candidates among the ones this combination would hand to CEM.
    main = targets[0]
    summary["stacked"] = {}
    for q in [m for m in models if m.startswith(main + ":")]:
        for s_i, s in enumerate(steps):
            rows = []
            for draft in models:
                if draft == main or ":" in draft or secs[draft] >= secs[main]:
                    continue
                for t in tops:
                    ms = []
                    for p in probs:
                        cd, cq, ct = (p["cost"][m][:, s_i] for m in (draft, q, main))
                        elites_t = ct.topk(ELITES, largest=False).indices
                        kept = cd.argsort()[:t]
                        chosen = kept[cq[kept].topk(min(ELITES, t), largest=False).indices]  # best first
                        spread = float(ct.median() - ct.min()) + 1e-12
                        xyz = p["actions_xyz"]
                        ms.append({"recall": float(torch.isin(elites_t, chosen).float().mean()),
                                   "plan_shift_cm": float((xyz[chosen, 0].mean(0) - xyz[elites_t, 0].mean(0)).norm()) * 100,
                                   "regret": float(ct[chosen[0]] - ct.min()) / spread})
                    cost = (secs[draft] + t / n * secs[q]) / secs[main]
                    agg = {k: mean_ci([m[k] for m in ms]) for k in ms[0]}
                    summary["stacked"][f"{draft}>{q}@{s}/M{t}"] = {"cost_ratio": cost, **{k: v[0] for k, v in agg.items()},
                                                                 "ci": {k: v[1] for k, v in agg.items()}}
                    rows.append([draft, f"M = {t}", f"{cost:.2f}", fmt([m["recall"] for m in ms]),
                                 fmt([m["plan_shift_cm"] for m in ms], 1), fmt([m["regret"] for m in ms])])
            if rows:
                lines += [f"## Draft pre-selects, {q} re-scores, goal {s} steps ahead", "",
                          f"Compared with {main} at full precision scoring every candidate.", "",
                          table(["draft", "quantized target re-scores", f"cost ÷ {main} alone", "elites kept",
                                 "plan shift, cm", "regret"], rows), ""]
    # Decision rule for the simulator run: cheapest draft and smallest M whose elite recall reaches the bar.
    main, s = targets[0], max(steps)
    options = []
    for draft in models:
        key = f"{draft}>{main}@{s}"
        if draft == main or ":" in draft or key not in summary["pairs"]:
            continue
        for t in (8, 16, 32):
            if t in tops and summary["pairs"][key][f"recall@{t}"] >= a.recall_bar:
                options.append({"draft": draft, "top_m": t, "recall": summary["pairs"][key][f"recall@{t}"],
                                "cost": summary["pairs"][key]["cost_ratio"] + t / n})
                break
    if options:
        decision = dict(min(options, key=lambda o: o["cost"]), qualified=True)
    else:
        fallback = [d for d in models if d != main and ":" not in d]
        best = max(fallback, key=lambda d: summary["pairs"][f"{d}>{main}@{s}"]["recall@32"])
        decision = {"draft": best, "top_m": 32, "recall": summary["pairs"][f"{best}>{main}@{s}"]["recall@32"],
                    "cost": summary["pairs"][f"{best}>{main}@{s}"]["cost_ratio"] + 32 / n, "qualified": False}
    summary["decision"] = decision
    if decision["qualified"]:
        verdict = (f"**{decision['draft']} with M = {decision['top_m']}** (keeps {decision['recall']:.0%}, about "
                   f"{decision['cost']:.2f} of the target-only cost).")
    else:
        verdict = (f"No setting qualified; falling back to {decision['draft']} with M = 32 (keeps "
                   f"{decision['recall']:.0%}).")
    lines += ["## Decision for the simulator run", "",
              f"Rule: cheapest draft and smallest M in 8/16/32 keeping at least {a.recall_bar:.0%} of {main}'s elites "
              f"at {s} steps. {verdict}", ""]
    (a.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.dir / "decision.json").write_text(json.dumps(decision, indent=2))
    (a.dir / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models-dir", type=Path, default=Path("models"))
    r.add_argument("--data", type=Path, required=True, help="DROID root from scripts/data_processing/convert_droid.py")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--models", nargs="+", default=["22m", "50m", "100m", "300m", "1b", "1b:w8a8_smooth+sage"],
                   help="<size>[:<quant>[+sage]]; quant defaults to fp16")
    r.add_argument("--targets", nargs="+", default=["1b", "300m"], help="reference models; the first is the main one")
    r.add_argument("--verify-pairs", nargs="*", default=["50m>1b", "22m>1b", "100m>1b"], help="draft>target")
    r.add_argument("--refine2-pairs", nargs="*", default=["50m>1b"], help="pairs that also get a second target pass")
    r.add_argument("--verify-every", type=int, default=3, help="run the verify passes on every n-th problem; 0: never")
    r.add_argument("--no-selfcheck", dest="selfcheck", action="store_false")
    r.add_argument("--encoder-from", default="100m", help="model dir whose encoder symlink is used to encode clips")
    r.add_argument("--n-clips", type=int, default=256)
    r.add_argument("--clip-seed", type=int, default=2026)
    r.add_argument("--starts", nargs="+", type=int, default=[0], help="context start frames within each clip")
    r.add_argument("--max-problems", type=int, default=10**9)
    r.add_argument("--candidates", type=int, default=64)
    r.add_argument("--batch-size", type=int, default=16)
    r.add_argument("--score-steps", nargs="+", type=int, default=[5, 10], help="goal distances, in frames")
    r.add_argument("--narrow", type=float, default=0.03, help="perturbation radius of the narrow candidates, m")
    r.add_argument("--broad", type=float, default=0.15, help="radius of the broad candidates, m")
    r.add_argument("--smooth-alpha", type=float, default=0.7)
    r.add_argument("--seed", type=int, default=0)
    rep = sub.add_parser("report")
    rep.add_argument("dir", type=Path)
    rep.add_argument("--recall-bar", type=float, default=0.9)
    a = p.parse_args()
    run(a) if a.command == "run" else report(a)


if __name__ == "__main__":
    main()
