# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Distil the target predictor (1B) into a small draft for the CEM cascade (handoff.md, 4.7).

The draft's only job in the cascade is to rank a CEM iteration's candidates like the target, so that the target's
elites are inside the draft's top M. Training data are the planner's own queries, saved by `run --save-contexts`:
for every planning decision the context it started from, and for every CEM iteration the candidate action sequences
with the target's rewards (`<trial>/contexts.pt`). A training step takes one (decision, iteration) group and a random
subset of its candidates, and combines

  feature loss   L1 between the student's and the teacher's predicted frames (the teacher runs in the loop, fp16,
                 KV-cached: the planner's own arithmetic)
  score loss     L1 between the student's rewards and the target's saved rewards (no teacher forward)
  rank loss      KL between the candidate distributions softmax(return / (tau * std)) of the teacher and the student

The student is trained through full forwards over the short history (context frames, then its own predictions),
which is the same function as the planner's KV-cached rollout (`check` measures the difference).

    python -m experiments.distill check --data outputs/ctx/eval_CoffeeMachine
    python -m experiments.distill train --data outputs/ctx/train_* --val outputs/ctx/val_* --out outputs/distill/x
    python -m experiments.distill agree --data outputs/ctx/eval_* --drafts 22m 100m 22m=outputs/distill/x/checkpoint

A checkpoint directory (config.json, world_model.pth.tar) loads into the cascade with
`run --cascade-draft 22m --cascade-draft-checkpoint <dir>`.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

STEPS = {"22m": "150k", "50m": "120k", "100m": "150k", "300m": "300k", "1b": "300k"}
SELECT = ("elite_recall", "real_error")  # what a training run's best checkpoint is chosen by


# ---------------------------------------------------------------- returns, losses, agreement (pure functions)

def rewards(preds, goal, stage_cost_weight=0.0):
    """Per-step, per-view rewards [n, H, V] of predicted frames [n, H, V, h, w, C] against goal [1, 1, V, h, w, C]:
    planner_cem.Scorer's objective (negative mean absolute feature difference) with mpc_utils.cem's stage-cost blend
    (w / H on every step plus 1 - w on the last; w = 0 scores the last step only)."""
    steps = preds.shape[1]
    r = -(goal.flatten(3, 5).to(preds.device) - preds.flatten(3, 5)).abs().float().mean(-1)  # [n, H, V]
    weight = torch.full((steps,), stage_cost_weight / steps, device=preds.device)
    weight[-1] += 1 - stage_cost_weight
    return r * weight[None, :, None]


def returns(reward, view_weights=None):
    """The scalar CEM ranks by: rewards summed over steps, weighted over views."""
    ret = reward.sum(1)
    w = view_weights or [1.0 / ret.shape[1]] * ret.shape[1]
    return (ret * torch.tensor(w, device=ret.device, dtype=ret.dtype)).sum(1)


def rank_loss(student, teacher, tau=0.5):
    """KL(teacher || student) between the candidate distributions softmax(return / (tau * teacher std)). Returns
    are centred within the group, so a constant offset costs nothing; tau is in units of the teacher's spread, and a
    small tau puts the weight on the teacher's best candidates (the ones the cascade must keep)."""
    scale = teacher.std().clamp_min(1e-8) * tau
    t = F.log_softmax((teacher - teacher.mean()) / scale, 0)
    s = F.log_softmax((student - student.mean()) / scale, 0)
    return (t.exp() * (t - s)).sum()


def agreement(student, teacher, m, k):
    """How a draft's returns order one group of candidates against the target's: Spearman correlation, the share of
    the target's k best inside the draft's m best (the cascade re-scores m and keeps k elites), and whether the
    target's single best is inside."""
    ranks = torch.stack([student.double().argsort().argsort().double(), teacher.double().argsort().argsort().double()])
    kept = set(student.topk(m).indices.tolist())
    best = teacher.topk(k).indices.tolist()
    return {"spearman": float(torch.corrcoef(ranks)[0, 1]),
            "elite_recall": sum(i in kept for i in best) / k,
            "best_kept": float(best[0] in kept)}


def groups(episodes):
    """One training / evaluation group per (decision, CEM iteration) of saved episodes [(name, contexts dict)]."""
    out = []
    for name, ep in episodes:
        for d in ep["decisions"]:
            for i, it in enumerate(d["iterations"]):
                out.append({"episode": name, "decision": d["decision"], "iteration": i, "context": d,
                            "goal": ep["goal"], "cem": ep["cem"], "plans": it["plans"], "rewards": it["rewards"]})
    return out


def real_groups(episodes, horizon=None):
    """Ground-truth groups for the fine-tuning control (plan section 12): one per window of `horizon` executed actions
    (default: the planner's rollout length). The single plan [1, H, A] is what the robot did after the decision's
    context frame, as recorded in the following decisions' warm-up, and the target [1, H, V, h, w, C] the frames the
    simulator then showed. No teacher is involved."""
    out = []
    for name, ep in episodes:
        ds, h = ep["decisions"], horizon or ep["cem"]["rollout"]
        for t in range(len(ds) - h):
            steps = ds[t + 1:t + 1 + h]
            for prev, d in zip(ds[t:t + h], steps):
                if not d["warmup"] or not torch.equal(d["warmup"][-1]["features"], prev["features"]):
                    raise ValueError(f"{name}: decision {d['decision']} does not start from the previous frame")
            out.append({"episode": name, "decision": ds[t]["decision"], "iteration": 0, "context": ds[t],
                        "goal": ep["goal"], "cem": ep["cem"],
                        "plans": torch.cat([d["warmup"][-1]["action"] for d in steps], 1),
                        "target": torch.cat([d["features"] for d in steps], 1)})
    return out


def real_error(windows, rollout, batch=16):
    """Mean L1 between a model's rollout of executed windows (real_groups) and the frames the simulator showed, every
    window weighted equally: the ground-truth training loss without gradient, used to validate a model fine-tuned on
    real frames (plan section 13). `rollout(contexts, plans, action_repeat)` returns predicted frames, one row per
    context; a call holds at most `batch` windows, all with the same number of warm-up steps."""
    if not windows:
        raise ValueError("no windows to measure the real-frame error on")
    buckets = {}
    for g in windows:
        buckets.setdefault(len(g["context"]["warmup"]), []).append(g)
    total = 0.0
    for rows in buckets.values():
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            pred = rollout([g["context"] for g in part], torch.cat([g["plans"] for g in part]),
                           part[0]["cem"]["action_repeat"])
            target = torch.cat([g["target"] for g in part]).to(pred.device)
            total += float((pred.float() - target.float()).abs().flatten(1).mean(1).sum())
    return total / len(windows)


def improves(select, value, best):
    """Whether a validation value is at least as good as the best so far under the checkpoint rule `select`: a higher
    elite recall, or a lower real-frame error. A tie keeps the later checkpoint; the first value always improves."""
    if select not in SELECT:
        raise ValueError(f"unknown checkpoint rule {select!r}; choose from {SELECT}")
    if best is None:
        return True
    return value >= best if select == "elite_recall" else value <= best


def load_episodes(roots):
    """[(name, contexts)] for every <root>/**/contexts.pt (a run directory or a directory of them)."""
    paths = sorted(p for root in roots for p in Path(root).rglob("contexts.pt"))
    if not paths:
        raise FileNotFoundError(f"no contexts.pt under {[str(r) for r in roots]}")
    return [(str(p.parent), torch.load(p, weights_only=False)) for p in paths]


# ---------------------------------------------------------------- models and rollouts

def load_predictor(models_dir, size, device="cuda", checkpoint_dir=None):
    """A predictor without encoder or decoder: the released checkpoint of `size`, or `checkpoint_dir`."""
    from app.robo_jepa.world_model import WorldModel
    if checkpoint_dir is not None:
        wm = WorldModel.load_pretrained(str(checkpoint_dir), load_encoder=False, load_decoder=False, device=device)
    else:
        wm = WorldModel.load_pretrained(str(Path(models_dir) / f"wm-scaling-{size}-norms"),
                                        weights_filename=f"cooldown_{size}_{STEPS[size]}.pth.tar",
                                        load_encoder=False, load_decoder=False, device=device)
    wm.transition_model.eval()
    return wm


def parse_draft(spec, models_dir, device="cuda"):
    """`<size>` (released) or `<size>=<checkpoint dir>`; returns (label, model)."""
    size, _, ckpt = spec.partition("=")
    return (spec if ckpt else size), load_predictor(models_dir, size, device, ckpt or None)


def cached_rollout(model, context, plans, device="cuda", action_repeat=1, batch=64):
    """Predicted frames [n, H, V, h, w, C] by the planner's own path (planner_cem.Scorer): the context's KV cache
    replayed on `model`, then one cached step per action, fp16 autocast, no gradient."""
    from .cascade_planner import DraftContext
    out = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        state = DraftContext.restore(model, context, device)
        for i in range(0, len(plans), batch):
            p = plans[i:i + batch]
            hist, preds = state.repeat(len(p)).to(device), []
            for h in range(p.shape[1]):
                for _ in range(action_repeat):
                    pred, hist = model.step(p[:, h:h + 1] / action_repeat, hist, no_grad=True, device=device,
                                            use_cache=True, batch=100)
                preds.append(pred)
            out.append(torch.cat(preds, 1))
            del hist
    return torch.cat(out)


def context_batch(contexts, n=None):
    """The history full_rollout starts from: one saved context repeated for n candidates, or a list of contexts, one
    row each (all with the same number of warm-up steps). Returns frames [b, T, V, h, w, C], states [b, T, S] or
    None, the warm-up actions (T - 1 tensors [b, 1, A]), embodiment ids [b, 1] and the view map [b, V]."""
    rows = list(contexts) if isinstance(contexts, (list, tuple)) else [contexts]
    if len({len(c["warmup"]) for c in rows}) != 1:
        raise ValueError("contexts differ in their number of warm-up steps")

    def cat(get):
        return torch.cat([get(c) for c in rows])

    frames = cat(lambda c: torch.cat([w["features"] for w in c["warmup"]] + [c["features"]], 1))
    states = None if rows[0]["states"] is None else cat(
        lambda c: torch.cat([w["states"] for w in c["warmup"]] + [c["states"]], 1))
    actions = [cat(lambda c, i=i: c["warmup"][i]["action"]) for i in range(len(rows[0]["warmup"]))]
    emb, view_map = cat(lambda c: c["embodiment_ids"]), cat(lambda c: c["view_map"])
    if not isinstance(contexts, (list, tuple)):
        def rep(x):
            return x.repeat(n, *[1] * (x.dim() - 1))
        frames, emb, view_map, actions = rep(frames), rep(emb), rep(view_map), [rep(a) for a in actions]
        states = None if states is None else rep(states)
    return frames, states, actions, emb, view_map


def full_rollout(model, context, plans, device="cuda", action_repeat=1):
    """The same predictions by full forwards over the short history (the context's frames, then the model's own
    predictions), mirroring WorldModel.step. Gradients flow when enabled: this is the training path. `context` is
    one saved context for all the plans, or a list with one context per plan."""
    from app.robo_jepa.embodiment_preprocessing import (get_action_preprocessor, get_state_preprocessor,
                                                        resolve_embodiment_name)
    from app.robo_jepa.world_model import compute_new_pose
    net, n = model.model, len(plans)
    frames, states, warmup_actions, emb, view_map = context_batch(context, n)
    emb, view_map = emb.to(device), view_map.to(device)
    emb_list = getattr(net, "embodiment_list", None)
    name = resolve_embodiment_name(emb, emb_list)
    pre_action, pre_state = get_action_preprocessor(name), get_state_preprocessor(name)

    def action_tokens(a):
        return a if a.shape[-1] == net.action_dim else pre_action(a, net.action_dim)

    feats = frames.to(device).float()
    poses = None
    if states is not None:
        poses = states.to(device).float()
        if poses.shape[-1] != net.state_dim:
            poses = pre_state(poses, net.state_dim)
    actions = [action_tokens(a.to(device).float()) for a in warmup_actions]
    actions = torch.cat(actions, 1) if actions else torch.zeros((n, 0, net.action_dim), device=device)
    preds = []
    for h in range(plans.shape[1]):
        for _ in range(action_repeat):
            action = action_tokens((plans[:, h:h + 1] / action_repeat).to(device).float())
            actions = torch.cat([actions, action], 1)
            out, _, _, _ = model.forward(feats, actions, states=poses, camera_extrinsics=None, view_map=view_map,
                                         embodiment_ids=emb, dt=None)
            pred = out[:, -1:]
            feats = torch.cat([feats, pred.to(feats.dtype)], 1)
            if net.state_tokens > 0:
                new_pose = compute_new_pose(poses[:, -1:], action, embodiment_ids=emb, embodiment_list=emb_list)
                if poses.shape[-1] != new_pose.shape[-1]:
                    new_pose = pre_state(new_pose, net.state_dim)
                poses = torch.cat([poses, new_pose.to(poses.dtype)], 1)
        preds.append(pred)
    return torch.cat(preds, 1)


def group_agreement(model, group_list, n, m, k, device="cuda", teachers=None):
    """Mean agreement of `model` (planner path) with the target's saved rewards over groups; each group's first n
    candidates are used (they are independent draws from that iteration's proposal). A group with a `reference`
    (returns [n] of another teacher for those candidates) is ranked against that instead."""
    rows = []
    for g in group_list:
        plans, cem = g["plans"][:n], g["cem"]
        preds = cached_rollout(model, g["context"], plans, device, cem["action_repeat"])
        student = returns(rewards(preds, g["goal"], cem["stage_cost_weight"]), cem["view_weights"]).cpu()
        teacher = (g["reference"][:n] if g.get("reference") is not None
                   else returns(g["rewards"][:n], cem["view_weights"]))
        rows.append({"episode": g["episode"], "decision": g["decision"], "iteration": g["iteration"],
                     **agreement(student, teacher, min(m, len(plans) - 1), k)})
    return rows


def cascade_sizes(n, rescore=None, elites=None):
    """(M, k) of a ranking evaluation over N candidates: the cascade re-scores M = N / 4 and keeps
    runner.elites(M, 0.25, 4) unless the setting fixes its own counts."""
    m = rescore or n // 4
    return m, elites or min(max(2, m // 2), max(4, round(0.25 * m)))


def mean_rows(rows, keys=("spearman", "elite_recall", "best_kept")):
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def paired_agreement(rows, reference_rows, key="elite_recall", n=10000, seed=0):
    """Step 1 of the decision rule: `key` averaged per episode for a draft and a reference draft on the same
    groups, the paired mean difference and its 95% bootstrap interval over episodes. Improves = interval above 0."""
    def per_episode(rs):
        acc = {}
        for r in rs:
            acc.setdefault(r["episode"], []).append(r[key])
        return {e: sum(v) / len(v) for e, v in acc.items()}

    a, b = per_episode(rows), per_episode(reference_rows)
    common = sorted(set(a) & set(b))
    diff = [a[e] - b[e] for e in common]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(n))
    lo, hi = means[int(0.025 * n)], means[int(0.975 * n)]
    return {"key": key, "episodes": len(common), "mean": sum(a[e] for e in common) / len(common),
            "reference_mean": sum(b[e] for e in common) / len(common), "difference": sum(diff) / len(diff),
            "lo": lo, "hi": hi, "improves": lo > 0}


def compare_agreement(args):
    """Table of drafts against a reference draft from `agree --out` files (the reference is the first)."""
    files = [json.loads(Path(f).read_text()) for f in args.files]
    def short(label):  # "22m=<...>/outputs/distill/<run>/final" -> "22m distilled (<run>)"
        size, _, ckpt = label.partition("=")
        return f"{size} distilled ({Path(ckpt).parent.name})" if ckpt else f"{size} released"

    drafts = {short(label): per_n for f in files for label, per_n in f["drafts"].items()}
    ref_label = next(iter(drafts))
    for n in drafts[ref_label]:
        ref = drafts[ref_label][n]
        print(f"\nN = {n}, M = {ref['m']}, elites k = {ref['k']} ({len(ref['rows'])} groups)\n")
        print(f"| draft | Spearman | 1B's elites kept | 1B's best kept | elites kept, per-episode difference to "
              f"{ref_label} | 95% interval | improves |")
        print("|---|---|---|---|---|---|---|")
        for label, per_n in drafts.items():
            if n not in per_n:
                continue
            d = per_n[n]
            cells = ["", "", ""]
            if label != ref_label:
                p = paired_agreement(d["rows"], ref["rows"])
                cells = [f"{p['difference']:+.3f} ({p['episodes']} episodes)", f"{p['lo']:+.3f} to {p['hi']:+.3f}",
                         "yes" if p["improves"] else "no"]
            print(f"| {label} | {d['spearman']:.3f} | {d['elite_recall']:.3f} | {d['best_kept']:.3f} | {cells[0]} | "
                  f"{cells[1]} | {cells[2]} |")


# ---------------------------------------------------------------- commands

def check(args):
    """Is the saved context enough to reproduce the target's rewards, and is the training path (full forwards) the
    planner's function (KV-cached steps)? Prints the differences for the first groups of the data."""
    gs = groups(load_episodes(args.data))
    first = [g for g in gs if g["episode"] == gs[0]["episode"] and g["iteration"] == 0]
    picked = first[:args.groups - 1] + first[-1:]  # the first decision has no warm-up; the last a shorter rollout
    for size in args.sizes:
        model = load_predictor(args.models_dir, size)
        for g in picked:
            plans, cem = g["plans"][:args.batch], g["cem"]
            t0 = time.perf_counter()
            cached = cached_rollout(model, g["context"], plans, action_repeat=cem["action_repeat"], batch=16)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                full16 = full_rollout(model, g["context"], plans, action_repeat=cem["action_repeat"])
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            # fp16 only: on ROCm the fused attention kernels refuse fp32 inputs with a mask ("No available kernel")
            r_cached = rewards(cached, g["goal"], cem["stage_cost_weight"]).cpu()
            r_full = rewards(full16, g["goal"], cem["stage_cost_weight"]).cpu()
            saved = g["rewards"][:args.batch]
            scale = float(cached.float().abs().mean())
            ret_c, ret_f = returns(r_cached, cem["view_weights"]), returns(r_full, cem["view_weights"])
            print(json.dumps({
                "size": size, "decision": g["decision"], "iteration": g["iteration"], "candidates": len(plans),
                "feature_scale": scale,
                "cached_vs_full_mean_abs": float((cached.float() - full16.float()).abs().mean()),
                "reward_cached_vs_saved_max_abs": float((r_cached - saved).abs().max()) if size == args.target else None,
                "return_spread": float(ret_c.std()),
                "return_cached_vs_full_max_abs": float((ret_c - ret_f).abs().max()),
                "spearman_cached_vs_full": agreement(ret_f, ret_c, 4, 2)["spearman"],
                "cached_s": t1 - t0, "full_s": t2 - t1}), flush=True)
        del model
        torch.cuda.empty_cache()


def agree(args):
    """Ranking agreement with the target's saved rewards for released or distilled drafts."""
    gs = groups(load_episodes(args.data))
    if args.max_groups:
        random.Random(0).shuffle(gs)
        gs = gs[:args.max_groups]
    result = {"data": [str(d) for d in args.data], "groups": len(gs), "drafts": {}}
    for spec in args.drafts:
        label, model = parse_draft(spec, args.models_dir)
        per_n = {}
        for n in args.samples:
            m, k = cascade_sizes(n, args.rescore, args.elites)
            rows = group_agreement(model, gs, n, m, k)
            first = [r for r in rows if r["iteration"] == 0]
            per_n[str(n)] = {"m": m, "k": k, **mean_rows(rows), "first_iteration": mean_rows(first), "rows": rows}
            print(f"{label} N={n} M={m} k={k}: spearman {per_n[str(n)]['spearman']:.3f}, target's elites kept "
                  f"{per_n[str(n)]['elite_recall']:.3f}, target's best kept {per_n[str(n)]['best_kept']:.3f} "
                  f"({len(rows)} groups)", flush=True)
        result["drafts"][label] = per_n
        del model
        torch.cuda.empty_cache()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")


def save_checkpoint(student, size, models_dir, out):
    """A directory WorldModel.load_pretrained reads: the released config.json and the weights."""
    out.mkdir(parents=True, exist_ok=True)
    source = Path(models_dir) / f"wm-scaling-{size}-norms"
    (out / "config.json").write_text((source / "config.json").read_text())
    state = {k: v.detach().cpu() for k, v in student.transition_model.state_dict().items()}
    tmp = out / "world_model.pth.tar.tmp"
    torch.save({"predictor": state}, tmp)
    tmp.replace(out / "world_model.pth.tar")


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    real = args.target == "real"
    train_groups = (real_groups(load_episodes(args.data), args.real_horizon) if real
                    else groups(load_episodes(args.data)))
    if args.max_episodes:
        keep = sorted({g["episode"] for g in train_groups})[:args.max_episodes]
        train_groups = [g for g in train_groups if g["episode"] in keep]
    val_groups = groups(load_episodes(args.val)) if args.val else []
    rng_val = random.Random(0)
    rng_val.shuffle(val_groups)
    val_groups = val_groups[:args.val_groups]
    val_real = real_groups(load_episodes(args.val), args.real_horizon) if args.select == "real_error" else []
    if args.select == "real_error" and not val_real:
        raise ValueError("--select real_error needs --val episodes with executed windows")
    n_eval = args.eval_samples
    m_eval, k_eval = cascade_sizes(n_eval, args.eval_rescore, args.eval_elites)
    student = load_predictor(args.models_dir, args.student, checkpoint_dir=args.init)
    teacher = (load_predictor(args.models_dir, args.teacher, checkpoint_dir=args.teacher_checkpoint)
               if args.feature_weight > 0 and not real else None)
    if teacher is not None and args.teacher_checkpoint:  # validate against this teacher, not the one that saved the data
        for g in val_groups:
            cem = g["cem"]
            frames = cached_rollout(teacher, g["context"], g["plans"][:n_eval], action_repeat=cem["action_repeat"],
                                    batch=args.teacher_batch)
            g["reference"] = returns(rewards(frames, g["goal"], cem["stage_cost_weight"]), cem["view_weights"]).cpu()
    own_reference = any("reference" in g for g in val_groups)
    buckets = {}  # ground-truth rows are stacked, so a batch holds contexts of one warm-up length
    for g in train_groups if real else ():
        buckets.setdefault(len(g["context"]["warmup"]), []).append(g)
    net = student.transition_model
    net.requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": torch.float32}[args.amp]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * max(0.1, 1 - s / args.steps))
    config = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) and v
                  and isinstance(v[0], Path) else v) for k, v in vars(args).items() if k != "func"}
    config.update(train_groups=len(train_groups), train_episodes=len({g["episode"] for g in train_groups}),
                  val_groups=len(val_groups), eval_m=m_eval, eval_k=k_eval,
                  student_parameters=sum(p.numel() for p in net.parameters()))
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    log = (out / "log.jsonl").open("a")

    def evaluate(step):
        """Logs the validation row of this step and returns the value the checkpoint rule reads."""
        net.eval()
        row = {"step": step}
        with torch.no_grad():
            if val_groups:
                row["eval"] = mean_rows(group_agreement(student, val_groups, n_eval, m_eval, k_eval))
            if own_reference:  # beside the agreement with this run's teacher: with the target that saved the data
                saved = [{k: v for k, v in g.items() if k != "reference"} for g in val_groups]
                row["eval_released"] = mean_rows(group_agreement(student, saved, n_eval, m_eval, k_eval))
            if val_real:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=args.amp != "none"):
                    row["real_error"] = real_error(
                        val_real, lambda c, p, r: full_rollout(student, c, p, action_repeat=r), args.batch)
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        return row["real_error"] if args.select == "real_error" else row["eval"]["elite_recall"]

    has_val = bool(val_real) if args.select == "real_error" else bool(val_groups)
    best = None
    if has_val:
        start = evaluate(0)
        if args.select == "elite_recall":  # a draft is kept only if it ranks at least as well as it started
            best = start
    started, window, skipped = time.perf_counter(), [], 0
    for step in range(1, args.steps + 1):
        if real:  # ground truth: executed windows, one context per row, against the frames the simulator showed
            pool = buckets[len(rng.choice(train_groups)["context"]["warmup"])]
            rows = rng.sample(pool, min(args.batch, len(pool)))
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=args.amp != "none"):
                pred = full_rollout(student, [g["context"] for g in rows], torch.cat([g["plans"] for g in rows]),
                                    action_repeat=rows[0]["cem"]["action_repeat"])
            target = torch.cat([g["target"] for g in rows]).cuda().float()
            losses = {"feature": (pred.float() - target).abs().mean()}
            loss = losses["feature"]
        else:
            g = rng.choice(train_groups)
            cem = g["cem"]
            idx = torch.tensor(rng.sample(range(len(g["plans"])), min(args.batch, len(g["plans"]))))
            plans, saved = g["plans"][idx], g["rewards"][idx].cuda()
            goal = g["goal"].cuda()
            with torch.enable_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=args.amp != "none"):
                pred = full_rollout(student, g["context"], plans, action_repeat=cem["action_repeat"])
            pred = pred.float()
            reward_s = rewards(pred, goal, cem["stage_cost_weight"])
            losses = {}
            if teacher is not None:
                target = cached_rollout(teacher, g["context"], plans, action_repeat=cem["action_repeat"],
                                        batch=args.teacher_batch).float()
                losses["feature"] = (pred - target).abs().mean()
                reward_t = rewards(target, goal, cem["stage_cost_weight"])
            else:
                reward_t = saved
            losses["score"] = (reward_s - reward_t).abs().sum(1).mean()
            losses["rank"] = rank_loss(returns(reward_s, cem["view_weights"]),
                                       returns(reward_t, cem["view_weights"]), args.tau)
            loss = (args.feature_weight * losses.get("feature", 0.0) + args.score_weight * losses["score"]
                    + args.rank_weight * losses["rank"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {losses}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        skipped += not bool(torch.isfinite(grad))  # the scaler skips such a step and lowers its scale
        if skipped > max(20, 0.05 * step):
            raise RuntimeError(f"non-finite gradients in {skipped} of {step} steps")
        scaler.step(opt)
        scaler.update()
        sched.step()
        if torch.isfinite(grad):
            window.append({"loss": float(loss), "grad": float(grad), **{k: float(v) for k, v in losses.items()}})
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "lr": sched.get_last_lr()[0], "elapsed_s": time.perf_counter() - started,
                   "skipped_steps": skipped, **{k: sum(w[k] for w in window) / len(window) for k in window[0]}}
            window = []
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if step % args.eval_every == 0 or step == args.steps:
            save_checkpoint(student, args.student, args.models_dir, out / "checkpoint")
            if has_val:
                value = evaluate(step)
                net.train(False)
                if improves(args.select, value, best):
                    best = value
                    save_checkpoint(student, args.student, args.models_dir, out / "checkpoint_best")
                    (out / "best.json").write_text(json.dumps({"step": step, args.select: value}) + "\n")
    (out / "done.json").write_text(json.dumps({"steps": args.steps, "elapsed_s": time.perf_counter() - started,
                                               "select": args.select, f"best_val_{args.select}": best}) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="context restore and training-path equivalence")
    c.add_argument("--data", type=Path, nargs="+", required=True)
    c.add_argument("--models-dir", type=Path, default=Path("models"))
    c.add_argument("--sizes", nargs="+", default=["1b", "22m"])
    c.add_argument("--target", default="1b", help="the size whose rewards the data holds")
    c.add_argument("--groups", type=int, default=4)
    c.add_argument("--batch", type=int, default=32)
    c.set_defaults(func=check)
    a = sub.add_parser("agree", help="ranking agreement of drafts with the target's saved rewards")
    a.add_argument("--data", type=Path, nargs="+", required=True)
    a.add_argument("--models-dir", type=Path, default=Path("models"))
    a.add_argument("--drafts", nargs="+", required=True, help="<size> or <size>=<checkpoint dir>")
    a.add_argument("--samples", type=int, nargs="+", default=[64, 128, 256], help="group sizes N (M = N / 4)")
    a.add_argument("--rescore", type=int, help="M (default N / 4)")
    a.add_argument("--elites", type=int, help="k, the cascade's elite count (default: the ObstacleReach rule, a "
                                               "quarter of M, at least 4)")
    a.add_argument("--max-groups", type=int, default=0)
    a.add_argument("--out", type=Path)
    a.set_defaults(func=agree)
    ca = sub.add_parser("compare", help="table of `agree --out` files; the first draft is the reference")
    ca.add_argument("files", type=Path, nargs="+")
    ca.set_defaults(func=compare_agreement)
    t = sub.add_parser("train", help="distil the teacher into the student")
    t.add_argument("--data", type=Path, nargs="+", required=True)
    t.add_argument("--val", type=Path, nargs="*", default=[])
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--models-dir", type=Path, default=Path("models"))
    t.add_argument("--student", default="22m")
    t.add_argument("--teacher", default="1b")
    t.add_argument("--teacher-checkpoint", type=Path, help="a checkpoint directory of the teacher's size in place of "
                   "the released one; validation agreement is then measured against this teacher's own returns")
    t.add_argument("--select", choices=SELECT, default="elite_recall", help="what the best checkpoint is chosen by: "
                   "validation elite recall (highest), or the real-frame error on the --val episodes (lowest; for a "
                   "model fine-tuned with --target real, chosen among the trained checkpoints only)")
    t.add_argument("--target", choices=("teacher", "real"), default="teacher",
                   help="real: no teacher; fine-tune on the executed actions and the frames the simulator showed")
    t.add_argument("--real-horizon", type=int, help="--target real: executed actions per window (default: the "
                                                    "planner's rollout length)")
    t.add_argument("--init", type=Path, help="start the student from this checkpoint directory (default: released)")
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--batch", type=int, default=64, help="candidates of one group per step")
    t.add_argument("--teacher-batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--feature-weight", type=float, default=1.0, help="0: no teacher forward (saved rewards only)")
    t.add_argument("--score-weight", type=float, default=0.0)
    t.add_argument("--rank-weight", type=float, default=0.0)
    t.add_argument("--tau", type=float, default=0.5)
    t.add_argument("--amp", choices=("fp16", "bf16", "none"), default="fp16",
                   help="student autocast: fp16 with gradient scaling (the planner's inference precision), bf16, or "
                        "none (fp32; on ROCm the fused attention kernels refuse fp32 with a mask)")
    t.add_argument("--max-episodes", type=int, default=0)
    t.add_argument("--val-groups", type=int, default=96)
    t.add_argument("--eval-samples", type=int, default=64, help="N of the validation groups (M = N / 4)")
    t.add_argument("--eval-rescore", type=int, help="M of the validation groups (default N / 4)")
    t.add_argument("--eval-elites", type=int, help="k of the validation groups (default: a quarter of M, at least 4)")
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=train)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
