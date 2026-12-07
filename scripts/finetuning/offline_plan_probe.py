"""Offline check of what the planner would do on recorded demos, without the robot.

For each episode: the context is one recorded frame (default: the first, arm low on the right, holding the bottle) with
its recorded pose; the goal is a recorded frame of the arm above the bin (default: the episode's last frame, or the
last frame of --goal-episode for a fixed goal image as in deployment). Three probes, all scored as the planner scores
(negative mean L1 between imagined and goal features, WorldModel.step with the KV cache):

* direction sweep: constant actions of --step-size metres along 24 directions in the vertical plane through the start
  and the goal (0 deg = level, straight towards the bin; 90 deg = straight up), each held for H steps. Reports which
  direction scores best and score(up) - score(towards the bin).
* demo rank: the score of the demo's own next H actions among the 24 sweep candidates (1 = the model prefers what
  the operator did).
* CEM: the repo's planner (mpc_utils.cem) from the same context; reports the first action of its plan, its angle in
  that plane and its cosine with the demo's displacement over the same time.

    python scripts/finetuning/offline_plan_probe.py --model-dir ../models/wm-1b-nero-lora/merged \
        --data ../data/nero_put_in_bin/val --out ../models/wm-1b-nero-lora/probe
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from decord import VideoReader  # noqa: E402

from app.robo_jepa.mpc import mpc_utils  # noqa: E402
from app.robo_jepa.world_model import WorldModel, WorldModelState  # noqa: E402

DTYPE = torch.bfloat16
RAW_FPS = 30
ANGLES = np.arange(0, 360, 15)


def load_episode(root, name):
    with h5py.File(os.path.join(root, name, "data.h5")) as h:
        rs = h["trajectory/observation/robot_state"]
        states = np.concatenate([np.array(rs["cartesian_position"]), np.array(rs["gripper_position"])], axis=1)
    return VideoReader(os.path.join(root, name, "front.mp4")), states.astype(np.float32)


def frame_features(wm, vr, idx):
    frame = vr[idx].asnumpy()[None]  # [1, H, W, 3] RGB
    return wm.encode(frame, size=(240, 320), dtype=DTYPE)[None, :, None].float()  # [1, 1, V=1, h, w, C], layer-normed


def make_state(feats, pose, view_id, emb_id, device):
    return WorldModelState.from_features(
        features=feats, states=torch.from_numpy(pose)[None, None].to(device),
        view_map=torch.tensor([[view_id]], device=device), embodiment_ids=torch.tensor([[emb_id]], device=device))


@torch.no_grad()
def score_sequences(wm, wm_state, goal, actions, device):
    """actions [N, H, 7] -> score after each step [N, H]; higher is better."""
    n, horizon = actions.shape[:2]
    history = wm_state.repeat(n).to(device)
    per_step = []
    with torch.amp.autocast("cuda", dtype=DTYPE):
        for h in range(horizon):
            pred, history = wm.step(actions[:, h:h + 1].to(device), history, no_grad=True, device=device,
                                    use_cache=True)
            per_step.append(mpc_utils.l1(goal.flatten(3, 5), pred.float().flatten(3, 5)).flatten().cpu())
    return torch.stack(per_step, dim=1).numpy()


def add_probe_args(p):
    p.add_argument("--stride", type=int, default=12, help="raw frames per planner step (12 = 0.4 s; demos move ~5 cm in that)")
    p.add_argument("--step-size", type=float, default=0.05, help="translation per step of the sweep, m")
    p.add_argument("--horizons", default="1,2,4")
    p.add_argument("--starts", default="0", help="context frames as fractions of the way from the first motion of the "
                                                 "arm to the end of the episode, e.g. 0,0.3,0.6")
    p.add_argument("--goal-episode", default=None, help="take the goal image from this episode's last frame")
    p.add_argument("--goal-ahead", type=int, default=None, help="subgoal: take the goal image from the same episode, "
                                                                "this many planner steps after the context frame")
    p.add_argument("--cem-samples", type=int, default=64)
    p.add_argument("--cem-steps", type=int, default=4)
    p.add_argument("--cem-horizon", type=int, default=2)
    p.add_argument("--cem-maxnorm", type=float, default=0.08)
    p.add_argument("--cem-init-std", type=float, default=0.04)
    p.add_argument("--stage-cost-weight", type=float, default=0.5)
    p.add_argument("--max-episodes", type=int, default=None)


def motion_onset(states, threshold=0.01):
    """First frame at which the tool has moved `threshold` m from where the episode starts (demos idle at first)."""
    moved = np.linalg.norm(states[:, :3] - states[0, :3], axis=1) > threshold
    return max(int(np.argmax(moved)) - 1, 0) if moved.any() else 0


def headline(summary, horizon):
    """The few numbers that say whether the planner would go up rather than level into the bin."""
    s, cem = summary[f"H{horizon}/mean"], summary["cem"]
    return {"n": summary["episodes"], "sweep_horizon": horizon,
            "demo_angle_deg": summary[f"H{horizon}/demo_angle_deg_median"],
            "real_frames_demo_gets_closer_fraction": summary[f"H{horizon}/real_frames"]["demo_gets_closer_to_goal_fraction"], "up_minus_towards_bin": s["mean_up_minus_towards_bin"],
            "up_beats_towards_bin_fraction": s["up_beats_towards_bin_fraction"],
            "best_direction_upward_fraction": s["best_direction_upward_fraction"], "spread": s["mean_spread"],
            "median_demo_rank_of_25": s["median_demo_rank_of_25"],
            "cem_first_action_upward_fraction": cem["first_action_upward_fraction"],
            "cem_cos_to_demo_first_action": cem["mean_cos_to_demo_first_action"],
            "cem_cos_to_demo_plan": cem["mean_cos_to_demo_plan"]}


@torch.no_grad()
def run_probe(wm, args, data, device="cuda", verbose=True):
    """Probe `wm` (in eval mode, with its encoder) on the episodes of `data`. Returns (summary, per-episode rows)."""
    horizons = [int(h) for h in str(args.horizons).split(",")]
    emb_id = list(wm.model.embodiment_list).index(args.embodiment)
    episodes = list(pd.read_csv(os.path.join(data, "dataset_index.csv"))["path"])[: args.max_episodes]
    fixed_goal = None
    if args.goal_episode:
        vr, _ = load_episode(os.path.dirname(data.rstrip("/")), args.goal_episode)
        fixed_goal = frame_features(wm, vr, len(vr) - 1)

    rows = []
    for name in episodes:
        vr, states = load_episode(data, name)
        goal = fixed_goal if fixed_goal is not None else frame_features(wm, vr, len(vr) - 1)
        onset = motion_onset(states)
        for frac in (float(s) for s in str(args.starts).split(",")):
            start = int(onset + frac * (len(vr) - 1 - onset))
            if start + args.stride * max(horizons) >= len(vr):
                continue
            wm_state = make_state(frame_features(wm, vr, start), states[start], args.view_id, emb_id, device)
            if getattr(args, "goal_ahead", None):
                goal = frame_features(wm, vr, min(start + args.stride * args.goal_ahead, len(vr) - 1))
            xyz0, xyz_goal = states[start, :3], states[-1, :3]
            lateral = (xyz_goal - xyz0) * np.array([1.0, 1.0, 0.0])
            lateral /= max(np.linalg.norm(lateral), 1e-6)  # level unit vector from the start towards the goal
            up = np.array([0.0, 0.0, 1.0])
            row = {"episode": name, "start_frame": start, "start_fraction": frac, "to_goal_m": (xyz_goal - xyz0).tolist(),
                   "to_goal_angle_deg": float(np.degrees(np.arctan2((xyz_goal - xyz0) @ up, (xyz_goal - xyz0) @ lateral)))}
            # constant actions: the rollout to the longest horizon contains the shorter ones as prefixes
            hmax = max(horizons)
            sweep = np.zeros((len(ANGLES), hmax, 7), dtype=np.float32)
            for i, a in enumerate(np.radians(ANGLES)):
                sweep[i, :, :3] = args.step_size * (np.cos(a) * lateral + np.sin(a) * up)
            demo_all = np.zeros((1, hmax, 7), dtype=np.float32)
            idx_all = start + args.stride * np.arange(hmax + 1)
            demo_all[0, :, :3] = np.diff(states[idx_all, :3], axis=0)  # translation only, as the planner samples
            per_step = score_sequences(wm, wm_state, goal, torch.from_numpy(np.concatenate([sweep, demo_all])), device)
            for horizon in horizons:
                idx = idx_all[: horizon + 1]
                demo_disp = demo_all[0, :horizon, :3].sum(0)
                terminal, mean = per_step[:, horizon - 1], per_step[:, :horizon].mean(1)
                for tag, s in (("terminal", terminal), ("mean", mean)):
                    best = int(np.argmax(s[:-1]))
                    row[f"H{horizon}/{tag}/best_angle_deg"] = int(ANGLES[best])
                    row[f"H{horizon}/{tag}/up_minus_towards_bin"] = float(s[list(ANGLES).index(90)] - s[0])
                    row[f"H{horizon}/{tag}/spread"] = float(s[:-1].max() - s[:-1].min())
                    row[f"H{horizon}/{tag}/demo_rank"] = int(1 + (s[:-1] > s[-1]).sum())
                    row[f"H{horizon}/{tag}/scores"] = s[:-1].tolist()
                    row[f"H{horizon}/{tag}/demo_score"] = float(s[-1])
                # the same cost on the frames the camera really saw: does the demo itself get closer to the goal?
                real_now = mpc_utils.l1(goal.flatten(3, 5), wm_state.features.float().to(goal.device).flatten(3, 5))
                real_next = mpc_utils.l1(goal.flatten(3, 5), frame_features(wm, vr, int(idx[-1])).flatten(3, 5))
                row[f"H{horizon}/real_score_now"] = float(real_now.flatten()[0])
                row[f"H{horizon}/real_score_after_demo"] = float(real_next.flatten()[0])
                row[f"H{horizon}/demo_angle_deg"] = float(np.degrees(np.arctan2(demo_disp @ up, demo_disp @ lateral)))
                row[f"H{horizon}/demo_disp_m"] = float(np.linalg.norm(demo_disp))
            # the repo's CEM planner from the same context
            np.random.seed(args.seed), torch.manual_seed(args.seed)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
                _, means, _ = mpc_utils.cem(
                    wm, wm_state.to("cpu"), goal, rollout=args.cem_horizon, cem_steps=args.cem_steps,
                    samples=args.cem_samples, cutoff=0.75, maxnorm=args.cem_maxnorm,
                    robot_init_std=args.cem_init_std, translation_only=True, use_gripper=False,
                    proposal_distribution="gaussian", final_selection="best",
                    stage_cost_weight=args.stage_cost_weight, device=device, use_cache=True)
            plan = means[-1][:, :3].float().numpy()
            first = plan[0]
            demo_first = states[start + args.stride, :3] - states[start, :3]
            row["cem/first_action_m"] = first.tolist()
            row["cem/first_angle_deg"] = float(np.degrees(np.arctan2(first @ up, first @ lateral)))
            row["cem/first_up_fraction"] = float(first @ up / max(np.linalg.norm(first), 1e-6))
            row["cem/cos_to_demo"] = float(first @ demo_first / max(np.linalg.norm(first) * np.linalg.norm(demo_first),
                                                                   1e-6))
            row["cem/plan_cos_to_demo"] = float(
                plan.sum(0) @ (states[start + args.stride * args.cem_horizon, :3] - states[start, :3])
                / max(np.linalg.norm(plan.sum(0)) * np.linalg.norm(
                    states[start + args.stride * args.cem_horizon, :3] - states[start, :3]), 1e-6))
            rows.append(row)
            if verbose:
                print(f"{name}@{start}: demo heads {row[f'H{horizons[0]}/demo_angle_deg']:.0f} deg | sweep best "
                      + ", ".join(f"H{h} {row[f'H{h}/terminal/best_angle_deg']} deg" for h in horizons)
                      + f" | CEM first action {row['cem/first_angle_deg']:.0f} deg, cos to demo {row['cem/cos_to_demo']:.2f}",
                      flush=True)

    summary = summarize(rows, horizons)
    fracs = sorted({r["start_fraction"] for r in rows})
    if len(fracs) > 1:
        summary["by_start"] = {str(fr): summarize([r for r in rows if r["start_fraction"] == fr], horizons)
                               for fr in fracs}
    return summary, rows


def summarize(rows, horizons):
    def frac_up(key):  # fraction with the best / planned direction within 45 deg of straight up
        return float(np.mean([45 <= r[key] % 360 <= 135 for r in rows]))

    summary = {"episodes": len(rows)}
    for h in horizons:
        for tag in ("terminal", "mean"):
            summary[f"H{h}/{tag}"] = {
                "best_direction_upward_fraction": frac_up(f"H{h}/{tag}/best_angle_deg"),
                "up_beats_towards_bin_fraction": float(np.mean([r[f"H{h}/{tag}/up_minus_towards_bin"] > 0 for r in rows])),
                "mean_up_minus_towards_bin": float(np.mean([r[f"H{h}/{tag}/up_minus_towards_bin"] for r in rows])),
                "mean_spread": float(np.mean([r[f"H{h}/{tag}/spread"] for r in rows])),
                "median_demo_rank_of_25": float(np.median([r[f"H{h}/{tag}/demo_rank"] for r in rows])),
                "mean_score_by_angle": np.mean([r[f"H{h}/{tag}/scores"] for r in rows], axis=0).tolist(),
            }
        summary[f"H{h}/real_frames"] = {
            "demo_gets_closer_to_goal_fraction": float(np.mean(
                [r[f"H{h}/real_score_after_demo"] > r[f"H{h}/real_score_now"] for r in rows])),
            "mean_real_gain": float(np.mean([r[f"H{h}/real_score_after_demo"] - r[f"H{h}/real_score_now"] for r in rows])),
            "mean_predicted_demo_score_minus_real": float(np.mean(
                [r[f"H{h}/terminal/demo_score"] - r[f"H{h}/real_score_after_demo"] for r in rows])),
        }
        summary[f"H{h}/demo_angle_deg_median"] = float(np.median([r[f"H{h}/demo_angle_deg"] for r in rows]))
    summary["cem"] = {
        "first_action_upward_fraction": frac_up("cem/first_angle_deg"),
        "mean_up_fraction": float(np.mean([r["cem/first_up_fraction"] for r in rows])),
        "mean_cos_to_demo_first_action": float(np.mean([r["cem/cos_to_demo"] for r in rows])),
        "mean_cos_to_demo_plan": float(np.mean([r["cem/plan_cos_to_demo"] for r in rows])),
    }
    summary["angles_deg"] = ANGLES.tolist()
    return summary


def print_summary(summary):
    for k, v in summary.items():
        if isinstance(v, dict) and k != "by_start":
            print(k, {a: round(b, 4) for a, b in v.items() if not isinstance(b, list)})
        elif k.endswith("median"):
            print(k, round(v, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--weights", default="world_model.pth.tar")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt")
    p.add_argument("--data", required=True, help="dataset root with dataset_index.csv (e.g. <dst>/val)")
    p.add_argument("--out", required=True)
    p.add_argument("--embodiment", default="franka")
    p.add_argument("--view-id", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lora", default=None, help="lora.pth / lora_step<N>.pth from lora_finetune.py, applied on top of "
                                                "--model-dir (then --model-dir/--weights are the base model)")
    add_probe_args(p)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    wm = WorldModel.load_pretrained(args.model_dir, load_decoder=False, load_encoder=True, device="cuda",
                                    weights_filename=args.weights, encoder_path=args.encoder)
    if args.lora:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from lora_finetune import load_lora

        load_lora(wm.model, args.lora)
    wm.eval()
    summary, rows = run_probe(wm, args, args.data)
    with open(os.path.join(args.out, "probe.json"), "w") as f:
        json.dump({"summary": summary, "args": vars(args), "episodes": rows}, f, indent=1)
    print_summary(summary)
    hmax = max(int(h) for h in args.horizons.split(","))
    for name, part in [("all", summary)] + list(summary.get("by_start", {}).items()):
        print(f"headline start={name}", {k: round(v, 4) for k, v in headline(part, hmax).items()})


if __name__ == "__main__":
    main()
