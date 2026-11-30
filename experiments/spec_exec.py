# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Frame-level draft-verify, actually executed: wall-clock time and fidelity against the target's own rollout.

Same problems as experiments/spec_fidelity.py (DROID holdout clips, planner-style candidates). For each draft
length K and tolerance tau, `spec_rollout.speculative_rollout` drafts K frames with the small predictor, verifies
them with one teacher-forced pass of the large one, keeps the accepted prefix and repeats until the horizon. The
verify pass processes the frames kept so far again, because the predictor cannot append several frames to a
non-empty KV cache; the times here are for the code as it is, and experiments/spec_cost.py bounds what a cached
verify could reach.

Reported per (K, tau): share of drafted frames accepted, verify rounds, time relative to the target's rollout,
error of the final frame against the target's rollout, and rank agreement of the candidate costs.

    python -m experiments.spec_exec run --models-dir models --data /data/droid --out results/spec_exec
    python -m experiments.spec_exec report results/spec_exec
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def tolerances(a):
    """Tolerances to try. `auto` takes quantiles of the step-1 draft error measured by spec_fidelity, so that
    roughly that share of first frames passes."""
    if a.taus != ["auto"]:
        return {f"{float(t):g}": float(t) for t in a.taus}
    pair, errs = f"{a.draft}>{a.target}", []
    for p in sorted((a.fidelity / "problems").glob("p*.pt")):
        d = torch.load(p, weights_only=False)
        if d.get("verify", {}).get(pair) is not None:
            errs.append(d["verify"][pair]["err"][:, 0])
    if not errs:
        raise SystemExit(f"no verify statistics for {pair} under {a.fidelity}; pass --taus explicitly")
    errs = torch.cat(errs).double()
    return {f"q{int(q * 100)}": float(torch.quantile(errs, q)) for q in a.quantiles}


@torch.no_grad()
def run(a):
    from . import fast_planner
    from .spec_fidelity import candidates, get_clips, load_models, problem, spearman
    from .spec_rollout import ar_rollout, goal_cost, rel_l1, speculative_rollout, warm_state
    sys.path.insert(0, str(ROOT / "scripts" / "evals"))
    fast_planner.apply()
    torch.set_grad_enabled(False)
    (a.out / "problems").mkdir(parents=True, exist_ok=True)
    taus = tolerances(a)
    taus["always"] = float("inf")  # every frame accepted: the draft's rollout, verified but never corrected
    print(f"tolerances: {taus}", flush=True)
    clips = get_clips(a)
    models = load_models([a.draft, a.target], a.models_dir, a.smooth_alpha)
    draft, target = models[a.draft]["wm"], models[a.target]["wm"]
    emb = torch.tensor([[list(target.model.embodiment_list).index("franka")]], device="cuda")
    horizon = max(a.score_steps)
    (a.out / "config.json").write_text(json.dumps(
        {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, "taus_resolved": taus,
         "gpu": torch.cuda.get_device_name()}, indent=2))
    t0, done = time.time(), 0
    for idx in range(0, len(clips), a.every):
        if done >= a.max_problems:
            break
        path = a.out / "problems" / f"p{idx:05d}.pt"
        if path.exists():
            done += 1
            continue
        pr = problem(clips[idx], 0, horizon, target.encoder_layernorm)
        if pr is None:
            continue
        g = torch.Generator().manual_seed(a.seed * 100003 + idx)
        cand, _ = candidates(pr["true_actions"], a.candidates, a.narrow, a.broad, g)
        cand = cand.to("cuda")
        ctx = {"f0": pr["f0"], "f1": pr["f1"], "p0": pr["p0"], "warm_action": pr["warm_action"],
               "view_map": pr["view_map"], "embodiment_ids": emb}
        goals = {s: pr["feats"][:, 1 + s] for s in a.score_steps}
        out = {"clip": clips[idx]["id"], "runs": {}}
        ref, poses, secs = {}, [], {"target": 0.0, "draft": 0.0}
        for name, wm in (("target", target), ("draft", draft)):
            state = warm_state(wm, pr["f0"], pr["f1"], pr["p0"], pr["p1"], pr["warm_action"], pr["view_map"], emb)
            frames = []
            for i in range(0, a.candidates, a.batch_size):
                f, p, s, _ = ar_rollout(wm, state.repeat(a.batch_size), cand[i:i + a.batch_size])
                frames.append(f.to(torch.float16))
                secs[name] += s
                if name == "target":
                    poses.append(p)
            ref[name] = torch.cat(frames)
            del state
        poses = torch.cat(poses)
        cost_ref = torch.stack([goal_cost(ref["target"][:, s - 1], goals[s])[0] for s in a.score_steps], 1).cpu()
        out.update(target_s=secs["target"], draft_s=secs["draft"],
                   draft_final_err=float(rel_l1(ref["draft"][:, -1:], ref["target"][:, -1:]).mean()))
        configs = [(k, name) for k in a.ks for name in taus]
        if done == 0:
            configs.append((1, "never"))  # nothing accepted: must reproduce the target's rollout
        for k, name in configs:
            tau = -1.0 if name == "never" else taus[name]
            frames, log = [], {"rounds": 0, "drafted": 0, "accepted": 0, "draft_s": 0.0, "verify_s": 0.0,
                               "rebuild_s": 0.0}
            sample_accept = []
            for i in range(0, a.candidates, a.batch_size):
                f, lg = speculative_rollout(draft, target, ctx, cand[i:i + a.batch_size], poses[i:i + a.batch_size],
                                            k, tau)
                frames.append(f)
                for key in log:
                    log[key] += lg[key]
                sample_accept.append(torch.stack(lg["sample_accept"], 1).sum(1))  # frames each sample would keep
            frames = torch.cat(frames)
            cost = torch.stack([goal_cost(frames[:, s - 1], goals[s])[0] for s in a.score_steps], 1).cpu()
            log.update(
                seconds=log["draft_s"] + log["verify_s"] + log["rebuild_s"],
                final_err=float(rel_l1(frames[:, -1:], ref["target"][:, -1:]).mean()),
                spearman=[spearman(cost[:, j], cost_ref[:, j]) for j in range(len(a.score_steps))],
                sample_accept_frac=float(torch.cat(sample_accept).mean()) / max(1, log["drafted"] / (a.candidates / a.batch_size)))
            out["runs"][f"K{k}/{name}"] = log
            del frames
        torch.save(out, path)
        done += 1
        best = max(out["runs"].items(), key=lambda kv: out["target_s"] / kv[1]["seconds"])
        print(f"[{done}/{a.max_problems}] target {out['target_s']:.2f}s draft {out['draft_s']:.2f}s | fastest "
              f"{best[0]}: {best[1]['seconds']:.2f}s, accepted {best[1]['accepted']}/{best[1]['drafted']}"
              + (f" | never-accept err {out['runs']['K1/never']['final_err']:.4f}" if "K1/never" in out["runs"] else "")
              + f" | {(time.time() - t0) / done:.0f} s/problem", flush=True)
        del ref, poses
        gc.collect()
    print("SPEC_EXEC_DONE", flush=True)


def report(a):
    from .spec_fidelity import fmt, mean_ci, table
    cfg = json.loads((a.dir / "config.json").read_text())
    probs = [torch.load(p, weights_only=False) for p in sorted((a.dir / "problems").glob("p*.pt"))]
    if not probs:
        raise SystemExit("no finished problems yet")
    steps = cfg["score_steps"]
    names = [k for k in probs[0]["runs"] if all(k in p["runs"] for p in probs)]
    lines = ["# Frame-level draft–verify, executed", "",
             f"{len(probs)} problems · {cfg['candidates']} candidates in batches of {cfg['batch_size']} · "
             f"{cfg['draft']} drafts, {cfg['target']} verifies · horizon {max(steps)} · {cfg['gpu']} · mean ± 95% CI", "",
             f"Target rollout alone: {mean_ci([p['target_s'] for p in probs])[0]:.2f} s. Draft rollout alone: "
             f"{mean_ci([p['draft_s'] for p in probs])[0]:.2f} s, with a final-frame error of "
             f"{mean_ci([p['draft_final_err'] for p in probs])[0]:.3f} against the target's rollout.", "",
             "τ: `qNN` is the NN-th percentile of the draft's step-1 error (so about NN% of first frames pass); "
             "`always` accepts everything. A batch advances by the prefix that all its samples accept.", ""]
    rows, summary = [], {}
    for name in names:
        runs = [p["runs"][name] for p in probs]
        rel = [p["target_s"] / r["seconds"] for p, r in zip(probs, runs)]
        k, tau = name.split("/")
        summary[name] = {"speedup": mean_ci(rel)[0], "speedup_ci": mean_ci(rel)[1],
                         "accepted": sum(r["accepted"] for r in runs) / sum(r["drafted"] for r in runs),
                         "accepted_per_sample": mean_ci([r["sample_accept_frac"] for r in runs])[0],
                         "rounds": mean_ci([r["rounds"] for r in runs])[0] / (cfg["candidates"] / cfg["batch_size"]),
                         "verify_share": mean_ci([r["verify_s"] / r["seconds"] for r in runs])[0],
                         "final_err": mean_ci([r["final_err"] for r in runs])[0],
                         "spearman": mean_ci([r["spearman"][-1] for r in runs])[0],
                         "spearman_ci": mean_ci([r["spearman"][-1] for r in runs])[1]}
        rows.append([k[1:], tau if tau in ("always", "never") else f"{tau} ({cfg['taus_resolved'][tau]:.3f})",
                     f"{summary[name]['accepted']:.0%}", f"{mean_ci([r['sample_accept_frac'] for r in runs])[0]:.0%}",
                     f"{mean_ci([r['rounds'] for r in runs])[0] / (cfg['candidates'] / cfg['batch_size']):.1f}",
                     fmt(rel), f"{mean_ci([r['draft_s'] / r['seconds'] for r in runs])[0]:.0%} / "
                     f"{mean_ci([r['verify_s'] / r['seconds'] for r in runs])[0]:.0%} / "
                     f"{mean_ci([r['rebuild_s'] / r['seconds'] for r in runs])[0]:.0%}",
                     fmt([r["final_err"] for r in runs], 3), fmt([r["spearman"][-1] for r in runs])])
    lines += [table(["K", "τ", "frames accepted (batch)", "frames accepted (per sample)", "verify rounds per rollout",
                     "speedup over target", "time: draft / verify / rebuild", "final-frame error vs target",
                     f"Spearman at step {steps[-1]}"], rows), ""]
    summary = {"problems": len(probs), "target_s": mean_ci([p["target_s"] for p in probs])[0],
               "draft_s": mean_ci([p["draft_s"] for p in probs])[0],
               "draft_final_err": mean_ci([p["draft_final_err"] for p in probs])[0],
               "never_err": [p["runs"]["K1/never"]["final_err"] for p in probs if "K1/never" in p["runs"]],
               "taus": cfg["taus_resolved"], "runs": summary}
    (a.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.dir / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models-dir", type=Path, default=Path("models"))
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fidelity", type=Path, help="spec_fidelity output, for --taus auto")
    r.add_argument("--draft", default="50m")
    r.add_argument("--target", default="1b")
    r.add_argument("--ks", nargs="+", type=int, default=[2, 4, 8])
    r.add_argument("--taus", nargs="+", default=["auto"], help="tolerances, or `auto` for quantiles of the draft error")
    r.add_argument("--quantiles", nargs="+", type=float, default=[0.5, 0.9])
    r.add_argument("--candidates", type=int, default=16)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--score-steps", nargs="+", type=int, default=[5, 10])
    r.add_argument("--max-problems", type=int, default=12)
    r.add_argument("--every", type=int, default=5, help="use every n-th clip")
    r.add_argument("--n-clips", type=int, default=256)
    r.add_argument("--clip-seed", type=int, default=2026)
    r.add_argument("--encoder-from", default="100m")
    r.add_argument("--narrow", type=float, default=0.03)
    r.add_argument("--broad", type=float, default=0.15)
    r.add_argument("--smooth-alpha", type=float, default=0.7)
    r.add_argument("--seed", type=int, default=0)
    rep = sub.add_parser("report")
    rep.add_argument("dir", type=Path)
    a = p.parse_args()
    run(a) if a.command == "run" else report(a)


if __name__ == "__main__":
    main()
