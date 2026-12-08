"""A goal-offset head on the world model's latents: how far, and in which direction, is the tool from the goal image?

offset(current, goal) = xyz_goal - xyz_current, in metres, in the robot base frame. Unlike progress_head.py (share of
the demo's remaining path, which only ever saw the arm come down onto the goal and so scores "down, next to the bin" as
finishing), the label is geometric and depends on the goal image: "current" is a recorded or imagined latent of any
stored frame, "goal" a recorded latent of ANY frame of ANY demo, so goals above, below and beside the tool all occur.
It trains on the latents progress_head.py extract already stored.

    python scripts/finetuning/goal_offset_head.py train
    # use it: --offset-head ../models/wm-1b-nero-lora/goal_offset_head.pt in simulate_cem_offline.py

Planner objective (OffsetObjective): latent L1 as before, minus weight * distance-to-go in metres, where
distance-to-go = |offset|, or with up_first > 0: |offset| + up_first * max(0, dz - tolerance), which makes height
still missing below the goal cost more than level distance, so the plan climbs to the goal's height before it crosses.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

GRID, DIM, SCALE = (15, 20), 1664, 0.1  # the network's output unit is 10 cm


class OffsetHead(nn.Module):
    """Per patch: [current, goal, current - goal] -> a small transformer over the 15 x 20 grid -> xyz offset."""

    def __init__(self, dim=DIM, width=192, depth=2, heads=4, dropout=0.1, tokens=GRID[0] * GRID[1]):
        super().__init__()
        self.proj = nn.Linear(3 * dim, width)
        self.pos = nn.Parameter(torch.zeros(1, tokens, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 3)
        self.drop = nn.Dropout(dropout)

    def forward(self, current, goal):
        """each [B, h, w, C] (goal broadcastable in B) -> xyz_goal - xyz_current [B, 3], metres"""
        goal = goal.expand(current.shape[0], *goal.shape[1:])
        x = torch.cat([current, goal, current - goal], dim=-1).flatten(1, 2)
        x = self.drop(self.proj(x)) + self.pos
        return self.out(self.norm(self.blocks(x)).mean(1)) * SCALE


def load_head(path, device="cuda"):
    ckpt = torch.load(path, map_location="cpu")
    head = OffsetHead(**ckpt["config"])
    head.load_state_dict(ckpt["state_dict"])
    return head.to(device).eval()


class OffsetObjective:
    """Planner objective: l1_weight * (negative latent L1 to the goal) - weight * distance-to-go (see module doc)."""

    def __init__(self, head, weight=1.0, l1_weight=1.0, up_first=0.0, tolerance=0.02):
        self.head, self.weight, self.l1_weight, self.up_first, self.tolerance = head, weight, l1_weight, up_first, tolerance

    @torch.no_grad()
    def __call__(self, goal, predicted):
        from app.robo_jepa.mpc import mpc_utils

        base = mpc_utils.l1(goal, predicted)
        with torch.amp.autocast("cuda", enabled=False):
            cur = predicted.reshape(predicted.shape[0], *GRID, DIM).float()
            off = self.head(cur, goal.reshape(1, *GRID, DIM).float().to(cur.device))
            to_go = off.norm(dim=1) + self.up_first * (off[:, 2] - self.tolerance).clamp(min=0)
        return self.l1_weight * base - self.weight * to_go.reshape(base.shape).to(base.dtype)


class Pairs:
    """Samples (current, goal, offset) from the stored latents of one split (progress_head.py extract)."""

    def __init__(self, data, feats, split, seed):
        with open(os.path.join(feats, "meta.json")) as f:
            meta = json.load(f)
        self.real = np.load(os.path.join(feats, "real.npy"), mmap_mode="r")
        self.pred = np.load(os.path.join(feats, "pred.npy"), mmap_mode="r")
        rows, xyz, prow, pxyz = [], [], [], []
        frame_xyz = {}
        for i, d in enumerate(meta["demos"]):
            if d["split"] != split:
                continue
            with h5py.File(os.path.join(data, d["name"], "data.h5")) as h:
                s = h["trajectory/observation/robot_state/cartesian_position"][:, :3]
            frame_xyz[i] = [s[f] for f in d["frames"]]
            rows += [d["first"] + k for k in range(len(d["frames"]))]
            xyz += frame_xyz[i]
        for p in meta["pred"][: meta["n_pred"]]:
            if p["demo"] in frame_xyz:
                prow.append(p["row"]), pxyz.append(frame_xyz[p["demo"]][p["index"]])
        self.rows, self.xyz = np.array(rows), np.array(xyz, np.float32)
        self.prow, self.pxyz = np.array(prow), np.array(pxyz, np.float32)
        self.rng = np.random.default_rng(seed)

    def sample(self, n, p_pred=0.5, force=None):
        """force: 'real' / 'pred' restricts what 'current' is (for evaluation)."""
        g = self.rng.integers(len(self.rows), size=n)
        use = self.rng.random(n) < (p_pred if force is None else float(force == "pred"))
        cr, cp = self.rng.integers(len(self.rows), size=n), self.rng.integers(len(self.prow), size=n)
        cur = np.stack([self.pred[self.prow[cp[i]]] if use[i] else self.real[self.rows[cr[i]]] for i in range(n)])
        cur_xyz = np.where(use[:, None], self.pxyz[cp], self.xyz[cr])
        goal = np.stack([self.real[self.rows[i]] for i in g])
        t = lambda a: torch.from_numpy(a.astype(np.float32)).cuda()  # noqa: E731
        return t(cur), t(goal), t(self.xyz[g] - cur_xyz)


def cmd_train(args):
    torch.manual_seed(args.seed)
    train, val = Pairs(args.data, args.feats, "train", args.seed), Pairs(args.data, args.feats, "val", 1234)
    config = {"width": args.width, "depth": args.depth, "dropout": args.dropout}
    head = OffsetHead(**config).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.1)
    print(f"train: {len(train.rows)} recorded + {len(train.prow)} imagined latents; held out: {len(val.rows)} + {len(val.prow)}",
          flush=True)

    def evaluate():
        head.eval()
        out = {}
        with torch.no_grad():
            for kind in ("real", "pred"):
                val.rng = np.random.default_rng(1234)
                err = []
                for _ in range(8):
                    c, g, y = val.sample(64, force=kind)
                    err.append((head(c, g) - y).abs())
                out[f"mae_xyz_cm_{kind}"] = (torch.cat(err).mean(0) * 100).cpu().numpy().round(2).tolist()
        head.train()
        return out

    head.train()
    running = []
    for step in range(1, args.steps + 1):
        c, g, y = train.sample(args.batch_size)
        c, g = c + args.noise * torch.randn_like(c), g + args.noise * torch.randn_like(g)
        loss = nn.functional.smooth_l1_loss(head(c, g) / SCALE, y / SCALE, beta=0.2)
        opt.zero_grad(set_to_none=True), loss.backward(), opt.step(), sched.step()
        running.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            e = evaluate()
            print(f"step {step}: train loss {np.mean(running):.4f} | held-out MAE per axis, cm: recorded "
                  f"{e['mae_xyz_cm_real']} imagined {e['mae_xyz_cm_pred']}", flush=True)
            running = []
    torch.save({"state_dict": head.state_dict(), "config": config, "eval": e, "args": vars(args)}, args.out)
    print("wrote", args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train"])
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--feats", default="../data/nero_put_in_bin/progress_feats")
    p.add_argument("--out", default="../models/wm-1b-nero-lora/goal_offset_head.pt")
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--noise", type=float, default=0.1, help="Gaussian noise added to both latents in training")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    cmd_train(args)


if __name__ == "__main__":
    main()
