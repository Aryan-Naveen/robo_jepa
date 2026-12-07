"""Map of the planner's cost on real images: for recorded tool positions, how far is the frozen V-JEPA 2.1 encoding of
that frame from the encoding of a goal image?

No world model is involved: every recorded frame (every --every-th) of every demo is encoded as the planner encodes
it (frozen encoder, layer norm) and compared with the goal frame's encoding (mean absolute difference, which is what
the planner scores, and mean squared difference). Writes

* <out>/goal_distance_<goal>.png:
    left:  side view of the bin; each 2.5 cm cell is coloured by the mean distance of the frames whose tool was there
           (darker = closer to the goal encoding);
    right: the same distance along the demos that go straight to above the bin, against the share of the path covered.
* <out>/goal_distance_<goal>.npz: per frame, the demo, frame number, tool position and both distances (re-plotted
  without the GPU if it already exists).

    python scripts/finetuning/visualize_goal_distance.py --goal-episode demo_009 --metric l1
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # light -> dark


def compute(args, cache):
    import torch

    from app.robo_jepa.world_model import WorldModel
    from offline_plan_probe import frame_features, load_episode

    wm = WorldModel.load_pretrained(args.model_dir, load_decoder=False, load_encoder=True, device="cuda",
                                    weights_filename=args.weights, encoder_path=args.encoder)
    wm.eval()
    index = pd.read_csv(os.path.join(args.data, "dataset_index.csv"))
    gvr, gstates = load_episode(args.data, args.goal_episode)
    goal_frame = len(gvr) - 1 if args.goal_frame is None else args.goal_frame
    goal = frame_features(wm, gvr, goal_frame)
    rows = []
    for k, (name, direct) in enumerate(zip(index["path"], index["direct"])):
        vr, states = load_episode(args.data, name)
        for f in range(0, len(vr), args.every):
            with torch.no_grad():
                d = (frame_features(wm, vr, f) - goal).float()
            rows.append((k, f, direct, *states[f, :3], d.abs().mean().item(), d.pow(2).mean().item()))
        if (k + 1) % 25 == 0 or k + 1 == len(index):
            print(f"{k + 1}/{len(index)} demos, {len(rows)} frames", flush=True)
    rows = np.array(rows, dtype=np.float64)
    np.savez(cache, demo=rows[:, 0].astype(int), frame=rows[:, 1].astype(int), direct=rows[:, 2].astype(int),
             xyz=rows[:, 3:6], l1=rows[:, 6], mse=rows[:, 7], names=np.array(index["path"]),
             goal_xyz=gstates[goal_frame, :3], goal_frame=goal_frame)


def plot(args, cache, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    from visualize_cem_bin import Scene

    scene = Scene(args.calibration or os.path.join(args.data, "scene_calibration.json"))
    c = np.load(cache, allow_pickle=True)
    val = c[args.metric]
    name = {"l1": "mean absolute difference", "mse": "mean squared difference"}[args.metric]
    x, z = scene.right_of_bin(c["xyz"]), c["xyz"][:, 2]
    cmap = LinearSegmentedColormap.from_list("closer", RAMP[::-1])  # low distance (close to the goal) = dark
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.6), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})

    # left: mean distance per cell of the side view
    cell = args.cell
    xe = np.arange(-scene.width - 0.10, 0.45 + cell, cell)
    ze = np.arange(scene.table_z - 0.02, 0.66 + cell, cell)
    total, _, _ = np.histogram2d(x, z, [xe, ze], weights=val)
    count, _, _ = np.histogram2d(x, z, [xe, ze])
    mean = np.where(count >= args.min_frames, total / np.maximum(count, 1), np.nan)
    lo, hi = np.nanpercentile(mean, 2), np.nanpercentile(mean, 98)
    im = ax.pcolormesh(xe, ze, mean.T, cmap=cmap, vmin=lo, vmax=hi, edgecolors="white", linewidth=0.4)
    ax.add_patch(Rectangle((-scene.width, scene.table_z), scene.width, scene.rim_z - scene.table_z, fill=False,
                           edgecolor="#191919", linewidth=1.5))
    ax.text(-scene.width / 2, (scene.table_z + scene.rim_z) / 2, "bin", color="#191919", ha="center", va="center")
    ax.axhline(scene.table_z, color="#666666", linewidth=1)
    g = c["goal_xyz"]
    ax.plot(scene.right_of_bin(g)[0], g[2], marker="*", color="#f47230", markersize=16, markeredgecolor="white",
            markeredgewidth=1.2, linestyle="none", label="tool position in the goal image")
    ax.set_aspect("equal"), ax.set_xlim(xe[0], xe[-1]), ax.set_ylim(ze[0], ze[-1])
    ax.set_xlabel("distance of the tool to the right of the bin's right wall (m)")
    ax.set_ylabel("tool height in the robot frame (m)")
    ax.set_title(f"Real frames: {name} between the frame's encoding and the goal's\n"
                 f"mean per {cell * 100:.1f} cm cell of tool position, {len(val)} frames from {len(c['names'])} demos "
                 f"(side view, depth collapsed)", loc="left", fontsize=10, color="#191919")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(f"{name} to the goal encoding (darker = closer)", fontsize=9)
    cb.outline.set_visible(False)

    # right: along the direct demos, against the share of the path covered
    bins = np.linspace(0, 1, 21)
    per_demo = []
    for d in np.unique(c["demo"][c["direct"] == 1]):
        m = c["demo"] == d
        xyz, v = c["xyz"][m], val[m]
        seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        if seg.sum() < 0.2:
            continue
        p = np.concatenate([[0], np.cumsum(seg) / seg.sum()])
        ax2.plot(p, v, color="#9dc8f7", linewidth=0.6, alpha=0.5)
        per_demo.append(np.interp((bins[:-1] + bins[1:]) / 2, p, v))
    per_demo = np.array(per_demo)
    mid = (bins[:-1] + bins[1:]) / 2
    ax2.plot(mid, np.median(per_demo, axis=0), color="#1757ac", linewidth=2, label=f"median of {len(per_demo)} demos")
    ax2.plot([], [], color="#9dc8f7", linewidth=1, label="one demo")
    peak = int(np.argmax(np.median(per_demo, axis=0)))
    med = np.median(per_demo, axis=0)
    ax2.annotate(f"highest at {mid[peak]:.0%} of the path: {med[peak]:.3f}\n(start {med[0]:.3f}, end {med[-1]:.3f})",
                 xy=(mid[peak], med[peak]), xytext=(min(mid[peak] + 0.08, 0.55), med[peak] + 0.35 * (med.max() - med.min())),
                 fontsize=9, color="#191919", arrowprops=dict(arrowstyle="-", color="#666666", linewidth=0.8))
    ax2.set_xlabel("share of the tool's path covered (0 = start, 1 = above the bin)")
    ax2.set_ylabel(f"{name} to the goal encoding")
    ax2.set_title("The same distance along the demos that go straight to above the bin", loc="left", fontsize=10,
                  color="#191919")
    ax2.grid(color="#e6e6e6", linewidth=0.8), ax2.set_axisbelow(True), ax2.set_xlim(0, 1)
    ax2.legend(frameon=False, loc="lower left", fontsize=9)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"cells: {np.isfinite(mean).sum()}, distance range {np.nanmin(mean):.3f} .. {np.nanmax(mean):.3f}")
    print("median along direct demos:", np.round(med, 3).tolist())
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--goal-episode", default="demo_009", help="the goal image comes from this demo")
    p.add_argument("--goal-frame", type=int, default=None, help="default: its last frame")
    p.add_argument("--metric", default="l1", choices=["l1", "mse"], help="l1 is what the planner scores")
    p.add_argument("--every", type=int, default=6, help="encode every this-many-th recorded frame (6 = 5 Hz)")
    p.add_argument("--cell", type=float, default=0.025, help="cell size of the map, m")
    p.add_argument("--min-frames", type=int, default=3, help="cells with fewer frames are left blank")
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--calibration", default=None)
    p.add_argument("--model-dir", default="../models/wm-1b-nero-lora/merged", help="only its frozen encoder is used")
    p.add_argument("--weights", default="world_model.pth.tar")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt")
    p.add_argument("--out", default="../models/wm-1b-nero-lora/goal_distance")
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.goal_episode + ("" if args.goal_frame is None else f"_f{args.goal_frame}")
    cache = os.path.join(args.out, f"goal_distance_{tag}.npz")
    if args.recompute or not os.path.exists(cache):
        compute(args, cache)
    plot(args, cache, os.path.join(args.out, f"goal_distance_{tag}_{args.metric}.png"))


if __name__ == "__main__":
    main()
