"""Draw what CEM would do from recorded frames with the arm beside the recycling bin: up, or left into the bin?

Picks N random recorded frames in which the tool is to the right of the bin (between the table and just above the rim),
runs the repo's CEM planner from each with the image of the arm above the bin as the goal, and draws on the frame:

* the bin as a blue wireframe box (from the scene calibration: camera pose and bin box in the robot frame),
* the trajectory CEM selects as an arrow from the tool position, coloured and labelled by where it goes:
  UP, LEFT INTO BIN (heads for the bin below its rim: it reaches the wall, or would if continued), LEFT OVER RIM
  (towards the bin, high enough to clear it), AWAY / DOWN or STAYS PUT (moves less than 5 cm in total),
* the operator's own path over the same time as a thin white line.

Writes <out>/grid_seed<seed>.png (all N), <out>/side_view_seed<seed>.png (every arrow in one side view of the bin),
one PNG per sample and <out>/summary_seed<seed>.json.

    python scripts/finetuning/visualize_cem_bin.py --n 12 --seed 0
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from app.robo_jepa.mpc import mpc_utils  # noqa: E402
from app.robo_jepa.world_model import WorldModel  # noqa: E402
from offline_plan_probe import DTYPE, frame_features, load_episode, make_state, motion_onset  # noqa: E402

BLUE = (224, 125, 37)  # BGR of #257de0
OUTCOMES = {  # label -> (BGR, hex)
    "UP": ((148, 184, 0), "#00b894"),
    "LEFT INTO BIN": ((48, 114, 244), "#f47230"),
    "LEFT OVER RIM": ((0, 166, 242), "#f2a600"),
    "AWAY / DOWN": ((226, 76, 106), "#6a4ce2"),
    "STAYS PUT": ((156, 156, 156), "#9c9c9c"),
}


class Scene:
    """Camera projection and the bin box, both in the robot base frame (scene_calibration.json)."""

    def __init__(self, path):
        with open(path) as f:
            c = json.load(f)
        self.K, self.R, self.t = np.array(c["K"]), np.array(c["R_base_to_cam"]), np.array(c["t_base_to_cam"])
        self.size = tuple(c["image_size"])
        self.table_z, self.rim_z = c["table_z"], c["bin_rim_z"]
        self.foot = np.array(c["bin_footprint_xy"], dtype=np.float32)  # 4 corners, in order around the box
        self.centre = self.foot.mean(0)
        mids = (self.foot + np.roll(self.foot, -1, axis=0)) / 2
        k = int(np.argmax(mids[:, 1]))  # the wall on the arm's side: the right of the image, larger base-frame y
        self.wall_mid = mids[k]
        self.out = (self.wall_mid - self.centre) / np.linalg.norm(self.wall_mid - self.centre)  # outward normal
        self.width = float(2 * np.linalg.norm(self.wall_mid - self.centre))

    def project(self, points):
        uv = (np.atleast_2d(points) @ self.R.T + self.t) @ self.K.T
        return uv[:, :2] / uv[:, 2:3]

    def right_of_bin(self, xyz):
        """Distance of the tool to the right of the bin's right wall, m (negative: over or past the bin)."""
        return (np.atleast_2d(xyz)[:, :2] - self.wall_mid) @ self.out

    def inside_footprint(self, xy, margin):
        return cv2.pointPolygonTest(self.foot, (float(xy[0]), float(xy[1])), True) > -margin

    def draw_bin(self, img):
        corners = np.array([[x, y, z] for z in (self.table_z, self.rim_z) for x, y in self.foot])
        uv = self.project(corners).round().astype(int)
        for i in range(4):
            for a, b in ((i, (i + 1) % 4), (4 + i, 4 + (i + 1) % 4), (i, i + 4)):
                cv2.line(img, tuple(uv[a]), tuple(uv[b]), BLUE, 3, cv2.LINE_AA)


def classify(scene, path, margin, clearance):
    """path [H+1, 3]: tool positions along the plan. Returns (label, angle in the vertical plane towards the bin):
    0 deg = level, straight at the bin; 90 deg = straight up."""
    net = path[-1] - path[0]
    towards = -scene.out  # level direction from the arm's side into the bin
    angle = float(np.degrees(np.arctan2(net[2], net[:2] @ towards)))
    dense = np.concatenate([np.linspace(path[i], path[i + 1], 20) for i in range(len(path) - 1)])
    for q in dense:
        if scene.inside_footprint(q[:2], margin):
            # the first place the path is over the bin: below the rim it went through the wall
            return ("LEFT INTO BIN" if q[2] < scene.rim_z + clearance else "LEFT OVER RIM"), angle
    if np.linalg.norm(net) < 0.05:
        return "STAYS PUT", angle
    if 45 <= angle <= 135:
        return "UP", angle
    if -45 < angle < 45:  # heading for the bin without reaching it yet: judged by the height it ends at
        return ("LEFT INTO BIN" if path[-1, 2] < scene.rim_z + clearance else "LEFT OVER RIM"), angle
    return "AWAY / DOWN", angle


def draw_path(img, uv, colour, thickness=5):
    uv = uv.round().astype(int)
    for a, b in zip(uv[:-2], uv[1:-1]):
        cv2.line(img, tuple(a), tuple(b), (0, 0, 0), thickness + 4, cv2.LINE_AA)
    tip = max(0.15, min(0.5, 28 / max(np.linalg.norm(uv[-1] - uv[-2]), 1)))
    cv2.arrowedLine(img, tuple(uv[-2]), tuple(uv[-1]), (0, 0, 0), thickness + 4, cv2.LINE_AA, tipLength=tip)
    for a, b in zip(uv[:-2], uv[1:-1]):
        cv2.line(img, tuple(a), tuple(b), colour, thickness, cv2.LINE_AA)
    cv2.arrowedLine(img, tuple(uv[-2]), tuple(uv[-1]), colour, thickness, cv2.LINE_AA, tipLength=tip)
    for p in uv[1:-1]:  # one dot per planner step
        cv2.circle(img, tuple(p), 5, (0, 0, 0), -1, cv2.LINE_AA), cv2.circle(img, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)


def text(img, s, org, scale=0.8, colour=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def side_view(scene, rows, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(8, 6.4), dpi=150)
    ax.add_patch(Rectangle((-scene.width, scene.table_z), scene.width, scene.rim_z - scene.table_z, fill=False,
                           edgecolor="#257de0", linewidth=2))
    ax.text(-scene.width / 2, (scene.table_z + scene.rim_z) / 2, "bin", color="#191919", ha="center", va="center")
    ax.axhline(scene.table_z, color="#666666", linewidth=1)
    ax.text(0.37, scene.table_z + 0.006, "table", color="#666666", ha="right", va="bottom", fontsize=9)
    seen = set()
    for r in rows:
        p = np.array(r["plan_path_m"])
        x, z = scene.right_of_bin(p), p[:, 2]
        colour = OUTCOMES[r["outcome"]][1]
        ax.plot(x[:-1], z[:-1], color=colour, linewidth=2, solid_capstyle="round",
                label=None if r["outcome"] in seen else r["outcome"])
        ax.annotate("", xy=(x[-1], z[-1]), xytext=(x[-2], z[-2]),
                    arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2, shrinkA=0, shrinkB=0))
        ax.plot(x[0], z[0], "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=2)
        seen.add(r["outcome"])
    ax.set_xlim(-scene.width - 0.08, 0.38)  # the bin on the left, as the camera sees it
    ax.set_aspect("equal")
    ax.set_ylim(scene.table_z - 0.03, max(0.62, max(np.array(r["plan_path_m"])[:, 2].max() for r in rows) + 0.04))
    ax.set_xlabel("distance of the tool to the right of the bin's right wall (m)")
    ax.set_ylabel("tool height in the robot frame (m)")
    ax.set_title(title, loc="left", fontsize=10, color="#191919")
    ax.grid(color="#e6e6e6", linewidth=0.8), ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(title="CEM's selected path (dot = start)", frameon=False, loc="upper left", fontsize=9, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=12, help="number of random frames")
    p.add_argument("--seed", type=int, default=0, help="selects the frames and seeds CEM")
    p.add_argument("--model-dir", default="../models/wm-1b-nero-lora/merged")
    p.add_argument("--weights", default="world_model.pth.tar")
    p.add_argument("--lora", default=None, help="lora_step<N>.pth applied on top of --model-dir (then the base model)")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt")
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--split", default="val", choices=["val", "train", "all"],
                   help="which demos to draw frames from (only those that go straight to above the bin)")
    p.add_argument("--calibration", default=None, help="default: <data>/scene_calibration.json")
    p.add_argument("--out", default=None, help="default: <model-dir>/../cem_bin_viz (or next to --lora)")
    p.add_argument("--goal-episode", default=None, help="one goal image for all: this episode's last frame "
                                                        "(default: the last frame of each frame's own episode)")
    p.add_argument("--max-height-above-rim", type=float, default=0.05, help="highest tool position sampled, m")
    p.add_argument("--min-right-of-bin", type=float, default=0.02, help="tool at least this far right of the wall, m")
    p.add_argument("--embodiment", default="franka")
    p.add_argument("--view-id", type=int, default=3)
    p.add_argument("--stride", type=int, default=12, help="raw frames per planner step (12 = 0.4 s)")
    p.add_argument("--cem-horizon", type=int, default=4)
    p.add_argument("--cem-samples", type=int, default=128, help="candidates per CEM iteration")
    p.add_argument("--cem-batch", type=int, default=32, help="candidates rolled out at once (lower it if VRAM runs out)")
    p.add_argument("--cem-steps", type=int, default=5)
    p.add_argument("--cem-maxnorm", type=float, default=0.08, help="largest translation per planner step, m")
    p.add_argument("--cem-init-std", type=float, default=0.04)
    p.add_argument("--stage-cost-weight", type=float, default=0.5)
    p.add_argument("--cem-selection", default="best", choices=["best", "mean"],
                   help="best: the single best-scoring sample of the last iteration (jagged); mean: the average of "
                        "the elite samples (smooth)")
    p.add_argument("--cem-cutoff", type=float, default=0.75, help="fraction of samples discarded each iteration")
    p.add_argument("--progress-head", default=None, help="progress_head.pt: add weight * progress(start, imagined, goal) "
                                                         "to the planner's score (progress_head.py)")
    p.add_argument("--progress-weight", type=float, default=0.2)
    p.add_argument("--latent-weight", type=float, default=1.0, help="weight of the latent-distance term (0: head only)")
    p.add_argument("--bin-margin", type=float, default=0.03, help="the path counts as over the bin this close to it, m")
    p.add_argument("--rim-clearance", type=float, default=0.05, help="tool height above the rim needed to clear it, m")
    p.add_argument("--cols", type=int, default=4)
    args = p.parse_args()
    device = "cuda"
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.lora or args.model_dir.rstrip("/"))), "cem_bin_viz")
    os.makedirs(out, exist_ok=True)
    scene = Scene(args.calibration or os.path.join(args.data, "scene_calibration.json"))

    # candidate frames: direct demos, from the arm's first motion on, with the tool to the right of the bin and no
    # higher than a little above its rim
    index = pd.read_csv(os.path.join(args.data, "dataset_index.csv"))
    index = index[(index["direct"] == 1) & ((args.split == "all") | (index["split"] == args.split))]
    rng = np.random.default_rng(args.seed)
    candidates = {}
    for name in index["path"]:
        _, states = load_episode(args.data, name)
        frames = np.arange(motion_onset(states), len(states) - args.stride * args.cem_horizon)
        ok = (scene.right_of_bin(states[frames]) > args.min_right_of_bin) & (
            states[frames, 2] < scene.rim_z + args.max_height_above_rim)
        if ok.any():
            candidates[name] = frames[ok]
    if not candidates:
        sys.exit("no frame with the tool beside the bin in this split")
    picks = []
    for _ in range(args.n):  # a random demo, then a random height within it, so heights are spread out
        name = rng.choice(sorted(candidates))
        _, states = load_episode(args.data, name)
        z = states[candidates[name], 2]
        picks.append((name, int(candidates[name][np.argmin(np.abs(z - rng.uniform(z.min(), z.max())))])))

    wm = WorldModel.load_pretrained(args.model_dir, load_decoder=False, load_encoder=True, device=device,
                                    weights_filename=args.weights, encoder_path=args.encoder)
    if args.lora:
        from lora_finetune import load_lora

        load_lora(wm.model, args.lora)
    wm.eval()
    emb_id = list(wm.model.embodiment_list).index(args.embodiment)
    head = None
    if args.progress_head:
        from progress_head import ProgressObjective, load_head

        head = load_head(args.progress_head, device)
    fixed_goal = None
    if args.goal_episode:
        vr, _ = load_episode(args.data, args.goal_episode)
        fixed_goal = (frame_features(wm, vr, len(vr) - 1), vr[len(vr) - 1].asnumpy())

    rows, tiles = [], []
    for i, (name, start) in enumerate(picks):
        vr, states = load_episode(args.data, name)
        goal, goal_rgb = fixed_goal or (frame_features(wm, vr, len(vr) - 1), vr[len(vr) - 1].asnumpy())
        now = frame_features(wm, vr, start)
        wm_state = make_state(now, states[start], args.view_id, emb_id, device)
        objective = ProgressObjective(head, now, args.progress_weight, args.latent_weight) if head else mpc_utils.l1
        np.random.seed(args.seed * 1000 + i), torch.manual_seed(args.seed * 1000 + i)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
            _, means, _ = mpc_utils.cem(
                wm, wm_state.to("cpu"), goal, rollout=args.cem_horizon, cem_steps=args.cem_steps,
                samples=args.cem_batch, num_batches=max(1, round(args.cem_samples / args.cem_batch)), cutoff=args.cem_cutoff, maxnorm=args.cem_maxnorm, robot_init_std=args.cem_init_std,
                translation_only=True, use_gripper=False, proposal_distribution="gaussian", final_selection=args.cem_selection,
                stage_cost_weight=args.stage_cost_weight, device=device, use_cache=True, objective=objective)
        plan = means[-1][:, :3].float().numpy()
        path = np.concatenate([states[start, None, :3], states[start, :3] + np.cumsum(plan, axis=0)])
        demo = states[start + args.stride * np.arange(args.cem_horizon + 1), :3]
        outcome, angle = classify(scene, path, args.bin_margin, args.rim_clearance)
        colour = OUTCOMES[outcome][0]

        img = cv2.resize(cv2.cvtColor(vr[start].asnumpy(), cv2.COLOR_RGB2BGR), scene.size, interpolation=cv2.INTER_CUBIC)
        scene.draw_bin(img)
        duv = scene.project(demo).round().astype(int)
        cv2.polylines(img, [duv], False, (0, 0, 0), 4, cv2.LINE_AA), cv2.polylines(img, [duv], False, (255, 255, 255), 2, cv2.LINE_AA)
        draw_path(img, scene.project(path), colour)
        u, v = scene.project(path[0])[0].round().astype(int)
        cv2.circle(img, (u, v), 9, (0, 0, 0), -1, cv2.LINE_AA), cv2.circle(img, (u, v), 6, colour, -1, cv2.LINE_AA)
        inset = cv2.resize(cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2BGR), (256, 144), interpolation=cv2.INTER_AREA)
        img[-154:-10, 10:266] = inset
        cv2.rectangle(img, (10, img.shape[0] - 154), (266, img.shape[0] - 10), (255, 255, 255), 2)
        text(img, "goal", (18, img.shape[0] - 128), 0.6)
        cv2.rectangle(img, (14, 14), (42, 42), (0, 0, 0), -1), cv2.rectangle(img, (17, 17), (39, 39), colour, -1)
        text(img, f"CEM: {outcome}  ({angle:.0f} deg)", (52, 38), 1.0)
        text(img, f"{name} frame {start}   tool {states[start, 2] - scene.rim_z:+.2f} m vs rim, "
                  f"{scene.right_of_bin(states[start])[0]:.2f} m right of bin", (14, 70), 0.6)
        text(img, "white line: operator's path", (14, 96), 0.55)
        cv2.imwrite(os.path.join(out, f"seed{args.seed}_{i:02d}_{name}_f{start}.png"), img)
        tiles.append(img)
        rows.append({"episode": name, "frame": start, "tool_xyz_m": states[start, :3].tolist(),
                     "height_vs_rim_m": float(states[start, 2] - scene.rim_z),
                     "right_of_bin_m": float(scene.right_of_bin(states[start])[0]), "outcome": outcome,
                     "angle_deg": angle, "plan_m": plan.tolist(), "plan_path_m": path.tolist(),
                     "demo_path_m": demo.tolist()})
        print(f"[{i + 1}/{args.n}] {name} frame {start}: tool {rows[-1]['height_vs_rim_m']:+.2f} m vs rim -> "
              f"{outcome} ({angle:.0f} deg)", flush=True)

    cols = min(args.cols, len(tiles))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    small = [cv2.resize(t, (640, 360), interpolation=cv2.INTER_AREA) for t in tiles]
    grid = np.concatenate([np.concatenate(small[r:r + cols], axis=1) for r in range(0, len(small), cols)], axis=0)
    cv2.imwrite(os.path.join(out, f"grid_seed{args.seed}.png"), grid)
    counts = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    side_view(scene, rows, os.path.join(out, f"side_view_seed{args.seed}.png"),
              f"CEM from {len(rows)} recorded frames beside the bin (seed {args.seed})\n"
              + ", ".join(f"{v} {k.lower()}" for k, v in counts.items() if v))
    with open(os.path.join(out, f"summary_seed{args.seed}.json"), "w") as f:
        json.dump({"counts": counts, "args": vars(args), "samples": rows}, f, indent=1)
    print("outcomes:", counts)
    print("wrote", os.path.join(out, f"grid_seed{args.seed}.png"), "and", os.path.join(out, f"side_view_seed{args.seed}.png"))


if __name__ == "__main__":
    main()
