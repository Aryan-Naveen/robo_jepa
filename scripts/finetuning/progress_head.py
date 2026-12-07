"""A task-progress head on the world model's latents, to add to the planner's latent-distance cost.

progress(start, current, goal) in [0, 1]: how far the scene has got from the start image to the goal image. Trained
on the demos that go straight to above the bin: for a demo and two of its frames s <= c the label is the share of the
remaining tool path covered, (p(c) - p(s)) / (1 - p(s)) with p = path length so far / total; for c before s (the arm
went backwards relative to the start) the label is 0. "current" is either the encoder's latent of the recorded frame
or the world model's own prediction of it (1-3 planner steps, translation-only actions, as the planner imagines).

    # 1. latents of the training demos (about 8 GB on disk, memory-mapped afterwards)
    python scripts/finetuning/progress_head.py extract
    # 2. the head
    python scripts/finetuning/progress_head.py train
    # 3. use it: --progress-head ../models/wm-1b-nero-lora/progress_head.pt --progress-weight 0.2
    #    in visualize_cem_bin.py / simulate_cem_offline.py
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

GRID, DIM = (15, 20), 1664
STORE_EVERY, STRIDE = 6, 12  # stored frames are 0.2 s apart; a planner step is 0.4 s = 2 stored frames


class ProgressHead(nn.Module):
    """Per patch: [current, current - start, current - goal] -> a small transformer over the 15 x 20 grid -> scalar."""

    def __init__(self, dim=DIM, width=192, depth=2, heads=4, dropout=0.1, tokens=GRID[0] * GRID[1]):
        super().__init__()
        self.proj = nn.Linear(3 * dim, width)
        self.pos = nn.Parameter(torch.zeros(1, tokens, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, start, current, goal):
        """each [B, h, w, C] (or broadcastable in B) -> progress [B] in [0, 1]"""
        b = current.shape[0]
        start, goal = start.expand(b, *start.shape[1:]), goal.expand(b, *goal.shape[1:])
        x = torch.cat([current, current - start, current - goal], dim=-1).flatten(1, 2)
        x = self.drop(self.proj(x)) + self.pos
        return torch.sigmoid(self.out(self.norm(self.blocks(x)).mean(1))).squeeze(-1)


def load_head(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu")
    head = ProgressHead(**ckpt["config"])
    head.load_state_dict(ckpt["state_dict"])
    return head.to(device).eval()


class ProgressObjective:
    """Planner objective: negative latent L1 to the goal (as mpc_utils.l1) + weight * progress(start, imagined, goal)."""

    def __init__(self, head, start_feats, weight, l1_weight=1.0):
        self.head, self.weight, self.l1_weight = head, weight, l1_weight
        self.start = start_feats.reshape(1, *GRID, DIM).float()

    @torch.no_grad()
    def __call__(self, goal, predicted):
        from app.robo_jepa.mpc import mpc_utils

        base = mpc_utils.l1(goal, predicted)
        with torch.amp.autocast("cuda", enabled=False):
            cur = predicted.reshape(predicted.shape[0], *GRID, DIM).float()
            g = goal.reshape(1, *GRID, DIM).float().to(cur.device)
            progress = self.head(self.start.to(cur.device), cur, g)
        return self.l1_weight * base + self.weight * progress.reshape(base.shape).to(base.dtype)


def path_progress(xyz, onset):
    """Share of the tool's path covered at each frame: 0 until the arm first moves, 1 at the last frame."""
    seg = np.linalg.norm(np.diff(xyz[onset:], axis=0), axis=1)
    p = np.concatenate([np.zeros(onset + 1), np.cumsum(seg) / max(seg.sum(), 1e-6)])
    return p[: len(xyz)]


def select_demos(data, first_n):
    index = pd.read_csv(os.path.join(data, "dataset_index.csv"))
    number = index["path"].str[5:].astype(int)
    return index[(index["direct"] == 1) & (number < first_n)]


def cmd_extract(args):
    from app.robo_jepa.world_model import WorldModel
    from offline_plan_probe import DTYPE, frame_features, load_episode, make_state, motion_onset

    os.makedirs(args.feats, exist_ok=True)
    sel = select_demos(args.data, args.first_n)
    plan = []  # per demo: stored frame numbers
    for name in sel["path"]:
        _, states = load_episode(args.data, name)
        onset = motion_onset(states)
        frames = list(range(onset, len(states), STORE_EVERY))
        if frames[-1] != len(states) - 1:
            frames.append(len(states) - 1)
        plan.append((name, states, onset, frames))
    n_real = sum(len(p[3]) for p in plan)
    n_pred = sum(len(range(0, len(p[3]) - 1, args.context_every)) * 3 for p in plan)  # upper bound
    print(f"{len(plan)} demos, {n_real} recorded latents, up to {n_pred} imagined latents "
          f"({(n_real + n_pred) * GRID[0] * GRID[1] * DIM * 2 / 2**30:.1f} GiB)", flush=True)
    real = np.lib.format.open_memmap(os.path.join(args.feats, "real.npy"), "w+", np.float16, (n_real, *GRID, DIM))
    pred = np.lib.format.open_memmap(os.path.join(args.feats, "pred.npy"), "w+", np.float16, (n_pred, *GRID, DIM))

    wm = WorldModel.load_pretrained(args.model_dir, load_decoder=False, load_encoder=True, device="cuda",
                                    weights_filename=args.weights, encoder_path=args.encoder)
    wm.eval()
    emb_id = list(wm.model.embodiment_list).index(args.embodiment)
    meta, r, q = {"demos": [], "pred": []}, 0, 0
    for d, (name, states, onset, frames) in enumerate(plan):
        vr, _ = load_episode(args.data, name)
        progress = path_progress(states[:, :3], onset)
        feats = {}
        for f in frames:
            feats[f] = frame_features(wm, vr, f)
            real[r + len(feats) - 1] = feats[f][0, 0, 0].cpu().numpy().astype(np.float16)
        split = sel[sel["path"] == name]["split"].item()
        meta["demos"].append({"name": name, "split": split, "first": r, "frames": frames,
                              "progress": [float(progress[f]) for f in frames]})
        # the model's own predictions of stored frames, 1-3 planner steps ahead, translation-only actions
        for i in range(0, len(frames) - 1, args.context_every):
            hist = make_state(feats[frames[i]], states[frames[i]], args.view_id, emb_id, "cuda").repeat(1).to("cuda")
            for step in range(1, 4):
                j = i + step * (STRIDE // STORE_EVERY)
                if j >= len(frames) or frames[j] != frames[i] + step * STRIDE:
                    break
                action = np.zeros((1, 1, 7), np.float32)
                action[0, 0, :3] = states[frames[j], :3] - states[frames[j] - STRIDE, :3]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
                    p, hist = wm.step(torch.from_numpy(action).to("cuda"), hist, no_grad=True, device="cuda", use_cache=True)
                pred[q] = p.float()[0, 0, 0].cpu().numpy().astype(np.float16)
                meta["pred"].append({"demo": d, "index": j, "context": i, "step": step, "row": q})
                q += 1
        r += len(frames)
        if (d + 1) % 20 == 0 or d + 1 == len(plan):
            print(f"{d + 1}/{len(plan)} demos, {r} recorded + {q} imagined latents", flush=True)
    real.flush(), pred.flush()
    meta["n_pred"] = q
    with open(os.path.join(args.feats, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("wrote", args.feats)


class Pairs:
    """Samples (start, current, goal, label) from the stored latents of one split."""

    def __init__(self, feats, split, seed):
        with open(os.path.join(feats, "meta.json")) as f:
            meta = json.load(f)
        self.real = np.load(os.path.join(feats, "real.npy"), mmap_mode="r")
        self.pred = np.load(os.path.join(feats, "pred.npy"), mmap_mode="r")
        self.demos = [d for d in meta["demos"] if d["split"] == split]
        keep = {id(d) for d in self.demos}
        self.preds = {}
        for p in meta["pred"]:
            if id(meta["demos"][p["demo"]]) in keep:
                self.preds.setdefault((meta["demos"][p["demo"]]["name"], p["index"]), []).append(p["row"])
        self.rng = np.random.default_rng(seed)

    def sample(self, n, p_pred=0.4, p_back=0.2, p_other_goal=0.5, force=None):
        """force: 'real' / 'pred' restricts what 'current' is (for evaluation)."""
        start, cur, goal, label, is_pred = [], [], [], [], []
        while len(label) < n:
            d = self.demos[self.rng.integers(len(self.demos))]
            prog, m = np.array(d["progress"]), len(d["frames"])
            c = int(self.rng.integers(m))
            if force != "pred" and self.rng.random() < p_back and c < m - 2:
                s = int(self.rng.integers(c + 1, m - 1))  # the start is after "current": the arm went backwards
                y = 0.0
            else:
                s = 0 if self.rng.random() < 0.5 else int(self.rng.integers(c + 1))
                if 1 - prog[s] < 0.1:
                    continue
                y = (prog[c] - prog[s]) / (1 - prog[s])
            rows = self.preds.get((d["name"], c))
            use_pred = rows is not None and (force == "pred" or (force is None and self.rng.random() < p_pred))
            if force == "pred" and not use_pred:
                continue
            g = d
            if self.rng.random() < p_other_goal:
                g = self.demos[self.rng.integers(len(self.demos))]
            cur.append(self.pred[rows[self.rng.integers(len(rows))]] if use_pred else self.real[d["first"] + c])
            start.append(self.real[d["first"] + s])
            goal.append(self.real[g["first"] + len(g["frames"]) - 1])
            label.append(y), is_pred.append(use_pred)
        t = lambda x: torch.from_numpy(np.stack(x).astype(np.float32)).cuda()  # noqa: E731
        return t(start), t(cur), t(goal), torch.tensor(label, dtype=torch.float32).cuda()


def cmd_train(args):
    torch.manual_seed(args.seed)
    train, val = Pairs(args.feats, "train", args.seed), Pairs(args.feats, "val", 1234)
    config = {"width": args.width, "depth": args.depth, "dropout": args.dropout}
    head = ProgressHead(**config).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
    print(f"{len(train.demos)} train / {len(val.demos)} held-out demos; head {sum(p.numel() for p in head.parameters()) / 1e6:.2f}M params",
          flush=True)

    def evaluate():
        head.eval()
        out = {}
        with torch.no_grad():
            for kind in ("real", "pred"):
                val.rng = np.random.default_rng(1234)
                err, base = [], []
                for _ in range(8):
                    s, c, g, y = val.sample(64, force=kind)
                    err.append((head(s, c, g) - y).abs()), base.append((y - y.mean()).abs())
                out[f"mae_{kind}"], out[f"mae_constant_{kind}"] = torch.cat(err).mean().item(), torch.cat(base).mean().item()
            # along each held-out demo from its first motion: does progress rise with time?
            rho, first, last = [], [], []
            for d in val.demos:
                x = torch.from_numpy(np.asarray(val.real[d["first"]: d["first"] + len(d["frames"])]).astype(np.float32)).cuda()
                p = head(x[:1], x, x[-1:]).cpu().numpy()
                rank = lambda v: np.argsort(np.argsort(v))  # noqa: E731
                rho.append(np.corrcoef(rank(p), np.arange(len(p)))[0, 1]), first.append(p[0]), last.append(p[-1])
            out.update(spearman_along_demo=float(np.mean(rho)), progress_at_start=float(np.mean(first)),
                       progress_at_goal=float(np.mean(last)))
        head.train()
        return out

    head.train()
    running = []
    for step in range(1, args.steps + 1):
        s, c, g, y = train.sample(args.batch_size)
        c = c + args.noise * torch.randn_like(c)
        loss = nn.functional.mse_loss(head(s, c, g), y)
        opt.zero_grad(set_to_none=True), loss.backward(), opt.step(), sched.step()
        running.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            e = evaluate()
            print(f"step {step}: train mse {np.mean(running):.4f} | held-out MAE recorded {e['mae_real']:.3f} imagined "
                  f"{e['mae_pred']:.3f} (constant guess {e['mae_constant_real']:.3f}) | along a demo: rank corr "
                  f"{e['spearman_along_demo']:.3f}, start {e['progress_at_start']:.2f} -> goal {e['progress_at_goal']:.2f}",
                  flush=True)
            running = []
    torch.save({"state_dict": head.state_dict(), "config": config, "eval": e, "args": vars(args)}, args.out)
    print("wrote", args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "train"])
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--feats", default="../data/nero_put_in_bin/progress_feats")
    p.add_argument("--first-n", type=int, default=200, help="use the direct demos numbered below this")
    p.add_argument("--model-dir", default="../models/wm-1b-nero-lora/merged")
    p.add_argument("--weights", default="world_model.pth.tar")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt")
    p.add_argument("--embodiment", default="franka")
    p.add_argument("--view-id", type=int, default=3)
    p.add_argument("--context-every", type=int, default=3, help="imagine from every this-many-th stored frame")
    p.add_argument("--out", default="../models/wm-1b-nero-lora/progress_head.pt")
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--noise", type=float, default=0.05, help="Gaussian noise added to the current latent in training")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    {"extract": cmd_extract, "train": cmd_train}[args.command](args)


if __name__ == "__main__":
    main()
