"""Closed-loop CEM without the robot: plan, "execute", look up the nearest recorded image, replan.

From a recorded start frame: CEM plans N steps towards the goal image; the first M planned steps are executed by adding
them to the tool position; the recorded frame (from any demo) whose tool position is nearest to where that lands
becomes the next observation, with its own recorded pose; repeat. A rollout ends when it

* REACHED GOAL: the tool is within --goal-radius of the goal image's pose,
* COLLISION: the executed motion enters the bin's footprint below the rim (through its wall),
* LEFT THE DATA: no recorded frame within --max-retrieval-dist of where it went (the demos never were there, so
  there is no image to continue from),
* STALLED: two replans in a row end at the frame they started from, or
* OUT OF STEPS: --max-replans used up.

Writes, per rollout, a film strip (one tile per replan: the retrieved frame, the bin as a blue wireframe, the path so
far and the new plan as an arrow), one side view of all rollouts, and a json.

    python scripts/finetuning/simulate_cem_offline.py --n 6 --seed 0 --plan-steps 4 --exec-steps 1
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
from scipy.spatial import cKDTree  # noqa: E402

from app.robo_jepa.mpc import mpc_utils  # noqa: E402
from app.robo_jepa.world_model import WorldModel  # noqa: E402
from offline_plan_probe import DTYPE, frame_features, load_episode, make_state, motion_onset  # noqa: E402
from visualize_cem_bin import Scene, draw_path, text  # noqa: E402

ENDS = {  # label -> (BGR, hex)
    "REACHED GOAL": ((148, 184, 0), "#00b894"),
    "COLLISION": ((48, 114, 244), "#f47230"),
    "LEFT THE DATA": ((226, 76, 106), "#6a4ce2"),
    "STALLED": ((156, 156, 156), "#9c9c9c"),
    "OUT OF STEPS": ((0, 166, 242), "#f2a600"),
}


def load_states(root, name):
    import h5py

    with h5py.File(os.path.join(root, name, "data.h5")) as h:
        rs = h["trajectory/observation/robot_state"]
        return np.concatenate([np.array(rs["cartesian_position"]), np.array(rs["gripper_position"])], axis=1).astype(np.float32)


def hits_bin(scene, a, b, margin, clearance):
    for q in np.linspace(a, b, 30):
        if scene.inside_footprint(q[:2], margin) and q[2] < scene.rim_z + clearance:
            return True
    return False


def side_view(scene, sims, goal_xyz, path, title):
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
    for s in sims:
        p = np.array(s["executed_path_m"])
        x, z = scene.right_of_bin(p), p[:, 2]
        colour = ENDS[s["end"]][1]
        ax.plot(x, z, color=colour, linewidth=2, marker="o", markersize=3.5, solid_capstyle="round",
                label=None if s["end"] in seen else s["end"])
        ax.plot(x[0], z[0], "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=2)
        if len(x) > 1:
            ax.annotate("", xy=(x[-1], z[-1]), xytext=(x[-2], z[-2]),
                        arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2, shrinkA=0, shrinkB=0))
        seen.add(s["end"])
    for g in goal_xyz:
        ax.plot(scene.right_of_bin(g)[0], g[2], marker="*", color="#191919", markersize=11, linestyle="none")
    ax.plot([], [], marker="*", color="#191919", markersize=11, linestyle="none", label="pose of the goal image")
    ax.set_xlim(-scene.width - 0.08, 0.38)  # the bin on the left, as the camera sees it
    ax.set_aspect("equal")
    ax.set_ylim(scene.table_z - 0.03, 0.66)
    ax.set_xlabel("distance of the tool to the right of the bin's right wall (m)")
    ax.set_ylabel("tool height in the robot frame (m)")
    ax.set_title(title, loc="left", fontsize=10, color="#191919")
    ax.grid(color="#e6e6e6", linewidth=0.8), ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(title="how each rollout ended (large dot = start)", frameon=False, loc="upper left", fontsize=9,
              title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=6, help="number of rollouts from random start frames beside the bin")
    p.add_argument("--seed", type=int, default=0, help="selects the start frames and seeds CEM")
    p.add_argument("--start-episode", default=None, help="one rollout from this demo instead of --n random ones")
    p.add_argument("--start-frame", type=int, default=None, help="with --start-episode (default: the arm's first motion)")
    p.add_argument("--plan-steps", type=int, default=4, help="N: CEM horizon, in planner steps")
    p.add_argument("--exec-steps", type=int, default=1, help="M: planned steps executed before replanning")
    p.add_argument("--max-replans", type=int, default=12)
    p.add_argument("--model-dir", default="../models/wm-1b-nero-lora/merged")
    p.add_argument("--weights", default="world_model.pth.tar")
    p.add_argument("--lora", default=None, help="lora_step<N>.pth applied on top of --model-dir (then the base model)")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt")
    p.add_argument("--data", default="../data/nero_put_in_bin")
    p.add_argument("--split", default="val", choices=["val", "train", "all"], help="demos the start frames come from")
    p.add_argument("--pool", default="all", choices=["all", "direct"],
                   help="demos whose frames can be retrieved: all 248, or only those that go straight to the bin")
    p.add_argument("--goal-episode", default=None, help="goal image: this demo's last frame (default: the start demo's)")
    p.add_argument("--calibration", default=None, help="default: <data>/scene_calibration.json")
    p.add_argument("--out", default=None, help="default: next to the model, in cem_offline_sim")
    p.add_argument("--max-retrieval-dist", type=float, default=0.06, help="farther than this from every frame: left the data, m")
    p.add_argument("--goal-radius", type=float, default=0.06, help="m")
    p.add_argument("--max-height-above-rim", type=float, default=0.05, help="highest random start, m")
    p.add_argument("--min-right-of-bin", type=float, default=0.02, help="m")
    p.add_argument("--embodiment", default="franka")
    p.add_argument("--view-id", type=int, default=3)
    p.add_argument("--cem-samples", type=int, default=64)
    p.add_argument("--cem-batch", type=int, default=32, help="candidates rolled out at once (lower it if VRAM runs out)")
    p.add_argument("--cem-steps", type=int, default=5)
    p.add_argument("--cem-maxnorm", type=float, default=0.08, help="largest translation per planner step, m")
    p.add_argument("--cem-init-std", type=float, default=0.04)
    p.add_argument("--cem-cutoff", type=float, default=0.75)
    p.add_argument("--cem-selection", default="best", choices=["best", "mean"])
    p.add_argument("--stage-cost-weight", type=float, default=0.5, help="0: only the last imagined frame is scored")
    p.add_argument("--progress-head", default=None, help="progress_head.pt: add weight * progress(start, imagined, goal) "
                                                         "to the planner's score (progress_head.py)")
    p.add_argument("--progress-weight", type=float, default=0.2)
    p.add_argument("--latent-weight", type=float, default=1.0, help="weight of the latent-distance term (0: head only)")
    p.add_argument("--offset-head", default=None, help="goal_offset_head.pt: subtract weight * predicted distance-to-go "
                                                       "from the planner's score (goal_offset_head.py)")
    p.add_argument("--offset-weight", type=float, default=1.0, help="per metre")
    p.add_argument("--offset-up-first", type=float, default=0.0, help="extra cost per metre of height still missing "
                                                                      "below the goal (0: straight-line distance)")
    p.add_argument("--bin-margin", type=float, default=0.03)
    p.add_argument("--rim-clearance", type=float, default=0.05)
    args = p.parse_args()
    device = "cuda"
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.lora or args.model_dir.rstrip("/"))), "cem_offline_sim")
    os.makedirs(out, exist_ok=True)
    scene = Scene(args.calibration or os.path.join(args.data, "scene_calibration.json"))
    rng = np.random.default_rng(args.seed)

    # every recorded frame, indexed by tool position
    index = pd.read_csv(os.path.join(args.data, "dataset_index.csv"))
    all_states = {name: load_states(args.data, name) for name in index["path"]}  # poses only: videos open on demand
    pool = index[index["direct"] == 1] if args.pool == "direct" else index
    refs = [(name, f) for name in pool["path"] for f in range(len(all_states[name]))]
    tree = cKDTree(np.concatenate([all_states[name][:, :3] for name in pool["path"]]))
    print(f"retrieval pool: {len(refs)} frames from {len(pool)} demos", flush=True)

    if args.start_episode:
        states = all_states[args.start_episode]
        starts = [(args.start_episode, args.start_frame if args.start_frame is not None else motion_onset(states))]
    else:
        cand = {}
        sel = index[(index["direct"] == 1) & ((args.split == "all") | (index["split"] == args.split))]
        for name in sel["path"]:
            states = all_states[name]
            frames = np.arange(motion_onset(states), len(states))
            ok = (scene.right_of_bin(states[frames]) > args.min_right_of_bin) & (
                states[frames, 2] < scene.rim_z + args.max_height_above_rim)
            if ok.any():
                cand[name] = frames[ok]
        starts = []
        for _ in range(args.n):
            name = rng.choice(sorted(cand))
            z = all_states[name][cand[name], 2]
            starts.append((name, int(cand[name][np.argmin(np.abs(z - rng.uniform(z.min(), z.max())))])))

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

    sims, goals = [], []
    for i, (name, frame) in enumerate(starts):
        goal_ep = args.goal_episode or name
        gvr, gstates = load_episode(args.data, goal_ep)
        goal, goal_xyz = frame_features(wm, gvr, len(gvr) - 1), gstates[-1, :3]
        goal_rgb = gvr[len(gvr) - 1].asnumpy()
        goals.append(goal_xyz)
        cur_ep, cur_f = name, frame
        objective = mpc_utils.l1
        if head:  # progress is measured from this rollout's first frame
            first_vr, _ = load_episode(args.data, name)
            objective = ProgressObjective(head, frame_features(wm, first_vr, frame), args.progress_weight, args.latent_weight)
        if args.offset_head:
            from goal_offset_head import OffsetObjective, load_head as load_offset_head

            objective = OffsetObjective(load_offset_head(args.offset_head, device), args.offset_weight, args.latent_weight,
                                        args.offset_up_first)
        executed, steps, tiles, end, still = [all_states[name][frame, :3].copy()], [], [], "OUT OF STEPS", 0
        for k in range(args.max_replans):
            vr, states = load_episode(args.data, cur_ep)  # one video open at a time
            pose = states[cur_f]
            wm_state = make_state(frame_features(wm, vr, cur_f), pose, args.view_id, emb_id, device)
            np.random.seed(args.seed * 100000 + i * 100 + k), torch.manual_seed(args.seed * 100000 + i * 100 + k)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
                _, means, _ = mpc_utils.cem(
                    wm, wm_state.to("cpu"), goal, rollout=args.plan_steps, cem_steps=args.cem_steps,
                    samples=args.cem_batch, num_batches=max(1, round(args.cem_samples / args.cem_batch)),
                    cutoff=args.cem_cutoff, maxnorm=args.cem_maxnorm, robot_init_std=args.cem_init_std,
                    translation_only=True, use_gripper=False, proposal_distribution="gaussian",
                    final_selection=args.cem_selection, stage_cost_weight=args.stage_cost_weight, device=device,
                    use_cache=True, objective=objective)
            plan = means[-1][:, :3].float().numpy()
            plan_path = np.concatenate([pose[None, :3], pose[:3] + np.cumsum(plan, axis=0)])
            target = plan_path[min(args.exec_steps, args.plan_steps)]
            dist, j = tree.query(target)
            nxt_ep, nxt_f = refs[j]

            img = cv2.resize(cv2.cvtColor(vr[cur_f].asnumpy(), cv2.COLOR_RGB2BGR), scene.size, interpolation=cv2.INTER_CUBIC)
            scene.draw_bin(img)
            if len(executed) > 1:
                huv = scene.project(np.array(executed)).round().astype(int)
                cv2.polylines(img, [huv], False, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.polylines(img, [huv], False, (255, 255, 255), 2, cv2.LINE_AA)
            draw_path(img, scene.project(plan_path), (148, 184, 0))
            u, v = scene.project(target)[0].round().astype(int)
            cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 3, cv2.LINE_AA)
            text(img, f"replan {k + 1}: showing {cur_ep} frame {cur_f}", (14, 38), 0.9)
            text(img, f"x = where {args.exec_steps} executed step(s) land; nearest recorded frame {dist * 100:.1f} cm away "
                      f"({nxt_ep} f{nxt_f})", (14, 70), 0.6)
            text(img, "white line: path executed so far   arrow: new plan", (14, 96), 0.55)
            if k == 0:
                inset = cv2.resize(cv2.cvtColor(goal_rgb, cv2.COLOR_RGB2BGR), (256, 144), interpolation=cv2.INTER_AREA)
                img[-154:-10, 10:266] = inset
                cv2.rectangle(img, (10, img.shape[0] - 154), (266, img.shape[0] - 10), (255, 255, 255), 2)
                text(img, "goal", (18, img.shape[0] - 128), 0.6)
            tiles.append(img)
            steps.append({"replan": k + 1, "shown_episode": cur_ep, "shown_frame": int(cur_f), "pose_xyz_m": pose[:3].tolist(),
                          "plan_m": plan.tolist(), "target_xyz_m": target.tolist(), "retrieval_dist_m": float(dist),
                          "next_episode": nxt_ep, "next_frame": int(nxt_f)})

            if hits_bin(scene, pose[:3], target, args.bin_margin, args.rim_clearance):
                executed.append(target)
                end = "COLLISION"
                break
            if dist > args.max_retrieval_dist:
                executed.append(target)
                end = "LEFT THE DATA"
                break
            nxt_xyz = all_states[nxt_ep][nxt_f, :3]
            still = still + 1 if np.linalg.norm(nxt_xyz - pose[:3]) < 0.01 else 0
            executed.append(nxt_xyz.copy())
            cur_ep, cur_f = nxt_ep, nxt_f
            if np.linalg.norm(nxt_xyz - goal_xyz) < args.goal_radius:
                end = "REACHED GOAL"
                break
            if still >= 2:
                end = "STALLED"
                break
        colour = ENDS[end][0]
        last = tiles[-1]
        cv2.rectangle(last, (14, last.shape[0] - 56), (42, last.shape[0] - 28), (0, 0, 0), -1)
        cv2.rectangle(last, (17, last.shape[0] - 53), (39, last.shape[0] - 31), colour, -1)
        text(last, f"ended: {end}", (52, last.shape[0] - 32), 1.0)
        cols = min(4, len(tiles))
        small = [cv2.resize(t, (640, 360), interpolation=cv2.INTER_AREA) for t in tiles]
        small += [np.zeros_like(small[0])] * (-len(small) % cols)
        strip = np.concatenate([np.concatenate(small[r:r + cols], axis=1) for r in range(0, len(small), cols)], axis=0)
        strip_path = os.path.join(out, f"sim_seed{args.seed}_{i:02d}_{name}_f{frame}.png")
        cv2.imwrite(strip_path, strip)
        to_goal = float(np.linalg.norm(np.array(executed[-1]) - goal_xyz))
        sims.append({"start_episode": name, "start_frame": int(frame), "goal_episode": goal_ep, "end": end,
                     "replans": len(steps), "final_distance_to_goal_m": to_goal,
                     "start_distance_to_goal_m": float(np.linalg.norm(executed[0] - goal_xyz)),
                     "executed_path_m": [np.asarray(e).tolist() for e in executed], "steps": steps, "strip": strip_path})
        print(f"[{i + 1}/{len(starts)}] {name} frame {frame}: {end} after {len(steps)} replans, "
              f"{sims[-1]['start_distance_to_goal_m']:.2f} -> {to_goal:.2f} m from the goal pose", flush=True)

    counts = {k: sum(s["end"] == k for s in sims) for k in ENDS}
    side = os.path.join(out, f"side_view_seed{args.seed}.png")
    side_view(scene, sims, goals, side,
              f"Offline closed-loop CEM, {len(sims)} rollouts (seed {args.seed}): plan {args.plan_steps}, execute "
              f"{args.exec_steps}, stage cost {args.stage_cost_weight}\n"
              + ", ".join(f"{v} {k.lower()}" for k, v in counts.items() if v))
    with open(os.path.join(out, f"summary_seed{args.seed}.json"), "w") as f:
        json.dump({"counts": counts, "args": vars(args), "rollouts": sims}, f, indent=1)
    print("ended:", counts)
    print("wrote", side, "and one film strip per rollout in", out)


if __name__ == "__main__":
    main()
