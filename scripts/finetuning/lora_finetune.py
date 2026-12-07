"""LoRA-finetune a released RoboJEPA predictor on one converted dataset, on a single GPU.

The frozen V-JEPA encoder and the frozen predictor weights are loaded as released. Trainable: a rank-r LoRA on every
attention (q, kv, proj) and MLP (fc1, fc2) linear of the predictor, plus the per-embodiment action / state input
projections and the embodiment token (only the chosen embodiment's slice receives gradient). The objective is the
cooldown recipe (docs/training.md): teacher-forced next-step L1 plus a K-step autoregressive rollout L1 from a random
prefix, with stop-gradient feedback and the fused single-backward rollout, in bf16 autocast.

Outputs in --out: train_log.jsonl, eval_step<N>.json (validation L1, teacher-forced and per rollout step, against the
released weights and a no-motion baseline), lora.pth (adapter + trained extras), and merged/ (config.json, encoder
link and world_model.pth.tar with the LoRA folded in: a directory WorldModel.load_pretrained reads as is).

    python scripts/finetuning/lora_finetune.py --data ../data/nero_put_in_bin --out ../models/wm-1b-nero-lora
"""

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import einops  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from app.robo_jepa.datasets.robot_video_dataset import RobotVideoDataset  # noqa: E402
from app.robo_jepa.transforms import make_transforms  # noqa: E402
from app.robo_jepa.world_model import WorldModel  # noqa: E402

DTYPE = torch.bfloat16
LORA_TARGETS = ("attn.q", "attn.kv", "attn.proj", "mlp.fc1", "mlp.fc2")
EXTRA_TRAINABLE = ("action_encoder.patch_embed.w", "action_encoder.patch_embed.b", "state_encoder.patch_embed.w",
                   "state_encoder.patch_embed.b", "embodiment_assignment_tokens")
RAW_FPS = 30


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale

    def delta(self):
        return (self.lora_b.float() @ self.lora_a.float()) * self.scale


def add_lora(model, rank, alpha):
    wrapped = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.startswith("predictor_blocks.") and name.endswith(LORA_TARGETS):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            lora = LoRALinear(module, rank, alpha).to(module.weight.device)
            setattr(parent, name.rsplit(".", 1)[1], lora)
            wrapped[name] = lora
    return wrapped


def load_lora(model, path):
    """Apply a lora.pth / lora_step<N>.pth saved by this script to a freshly loaded base predictor."""
    ckpt = torch.load(path, map_location="cpu")
    wrapped = add_lora(model, ckpt["rank"], ckpt["alpha"])
    with torch.no_grad():
        for name, ab in ckpt["lora"].items():
            wrapped[name].lora_a.copy_(ab["a"]), wrapped[name].lora_b.copy_(ab["b"])
        params = dict(model.named_parameters())
        for name, value in ckpt["extras"].items():
            params[name].copy_(value)
    return wrapped


def merged_state_dict(model, wrapped):
    """The predictor's state dict under its original keys, with every LoRA folded into its base weight."""
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith((".lora_a", ".lora_b")):
            continue
        sd[k.replace(".base.", ".")] = v.detach().float().cpu().clone()
    for name, lora in wrapped.items():
        sd[name + ".weight"] += lora.delta().detach().cpu()
    return sd


def make_dataset(root, args, train):
    augs = {
        "random_horizontal_flip": False, "reprob": 0.0, "auto_augment": False, "motion_shift": False,
        "crop_height": 240, "crop_width": 320,
        # the planner squashes the whole 16:9 frame to 240x320 (WorldModel.encode); training also sees mild crops
        "random_resize_aspect_ratio": [1.333, 1.777] if train else [1.777, 1.777],
        "random_resize_scale": [args.crop_scale, 1.0] if train else [1.0, 1.0],
    }
    return RobotVideoDataset(
        dataset_name="nero", data_path=None, cameras=["front"], view_map={"front": args.view_id},
        embodiment_name=args.embodiment, raw_fps=RAW_FPS, fps=args.fps,
        min_fps=args.min_fps if train and args.min_fps < args.fps else None, pose_dim=6, gripper_dim=1, joints_dim=7,
        s3_profile=None, s3_prefix=root.rstrip("/") + "/", pad_size=64, frames_per_clip=16,
        min_length_to_drop=args.min_length, transform=make_transforms(**augs), read_intermediate_frames=False,
        action_source="state_delta",
    )


def encode(encoder, video):
    """[B, C, V, T, H, W] normalised video -> [B, T, V, h, w, D] frozen-encoder features."""
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=DTYPE):
        b, _, v, t = video.shape[:4]
        h_, w_ = (s // encoder.vit.patch_size for s in video.shape[-2:])
        flat = einops.repeat(einops.rearrange(video, "b c v t h w -> (b t v) c h w"), "b c h w -> b c t h w", t=1)
        return einops.rearrange(encoder(flat.float()), "(b t v) (h w) c -> b t v h w c", b=b, t=t, v=v, h=h_, w=w_)


def to_device(batch, device):
    video, _, action, state, extrinsics, padding_mask, view_list, dt = batch[:8]
    f = lambda x: x.to(device, dtype=DTYPE, non_blocking=True)  # noqa: E731
    return f(video), f(action), f(state), f(extrinsics), f(padding_mask), view_list.to(device), f(dt)


def train_step(wm, video_f, action, state, extrinsics, padding_mask, view_list, dt, emb_ids, rollout_steps):
    """One accumulation of gradients: teacher forcing (half the loss) + fused K-step rollout from a random prefix."""
    stats, t0 = {}, time.time()
    with torch.amp.autocast("cuda", dtype=DTYPE):
        predicted, _, predicted_states, _ = wm.forward(video_f, action, state, extrinsics, view_map=view_list, dt=dt,
                                                       embodiment_ids=emb_ids)
        losses = wm.compute_loss(predicted, video_f, state=state, pred_state=predicted_states,
                                 padding_mask=padding_mask, shift=1, view_map=view_list)
    (losses["loss"] / 2).backward()
    stats["tf_l1"] = float(losses["l1_loss"])
    torch.cuda.synchronize()
    stats["tf_s"] = time.time() - t0
    total_steps = int(padding_mask.sum(1).min().item())
    wm.rollout_steps = max(2, min(rollout_steps, total_steps - 1))  # short clips: as many steps as they have
    with torch.amp.autocast("cuda", dtype=DTYPE):
        t = int(torch.randint(max(1, total_steps + 1 - wm.rollout_steps), size=(1,)))
        wm_state = wm.select_history(video_f, action, predicted.detach(), states=state,
                                     predicted_states=predicted_states, camera_extrinsics=extrinsics, dt=dt,
                                     prefix_len=t + 1)
        rollout_losses, _ = wm.rollout(
            wm_state, actions_suffix=action[:, t + 1:], features_suffix=video_f[:, t + 2:],
            states_suffix=state[:, t + 2:], dt=dt[:, t + 2:], action_noise=0.0, run_backward=True, loss_weight=0.5,
            padding_mask=padding_mask[:, t + 1:-1], view_map=view_list, embodiment_ids=emb_ids)
    per_step = rollout_losses["l1_loss"].float().flatten().tolist()
    stats["rollout_l1"], stats["rollout_l1_last"], stats["rollout_k"] = float(np.mean(per_step)), per_step[-1], len(
        per_step)
    return stats


@torch.no_grad()
def evaluate(wm, clips, device, emb_id, eval_steps):
    """Validation L1 per clip: teacher-forced, and steps 1..eval_steps of an open-loop rollout (the released eval's
    metric) from the first frame; `copy` is the same metric for predicting no change from the last context frame."""
    sums, cnts = defaultdict(float), defaultdict(int)
    for clip in clips:
        f = lambda x: x.to(device, dtype=DTYPE)  # noqa: E731
        video_f, action, state, extrinsics, dt = (f(clip[k]) for k in ("features", "action", "state", "extrinsics",
                                                                        "dt"))
        padding_mask, view_list = f(clip["padding_mask"]), clip["view_list"].to(device)
        emb_ids = torch.tensor([emb_id], device=device)
        if wm.encoder_layernorm:
            video_f = F.layer_norm(video_f, (video_f.size(-1),))
        with torch.amp.autocast("cuda", dtype=DTYPE):
            predicted, _, predicted_states, _ = wm.forward(video_f, action, state, extrinsics, view_map=view_list,
                                                           dt=dt, embodiment_ids=emb_ids)
            tf = wm.compute_loss(predicted, video_f, state=state, pred_state=predicted_states,
                                 padding_mask=padding_mask, shift=1, view_map=view_list)
            sums["teacher_forcing"] += float(tf["l1_loss"])
            cnts["teacher_forcing"] += 1
            # real frames are 0..valid. Step 1 is the teacher-forced prediction of frame 1 from frame 0; the rollout
            # then feeds predictions back: its h-th output is frame h + 2, i.e. step h + 2
            valid = int(padding_mask.sum())
            per_step = [float((predicted[:, 0].float() - video_f[:, 1].float()).abs().mean())]
            steps = min(eval_steps - 1, valid - 1)
            if steps >= 1:
                wm_state = wm.select_history(video_f, action, predicted, states=state,
                                             predicted_states=predicted_states, camera_extrinsics=extrinsics, dt=dt,
                                             prefix_len=1, suffix_len=1)
                rollout_losses, _ = wm.rollout(
                    wm_state, actions_suffix=action[:, 1:], features_suffix=video_f[:, 2:],
                    states_suffix=state[:, 2:], dt=dt[:, 2:], action_noise=0.0, suffix_len=1, run_backward=False,
                    padding_mask=padding_mask[:, 1:-1], rollout_steps=steps, view_map=view_list,
                    embodiment_ids=emb_ids)
                per_step += rollout_losses["l1_loss"].float().flatten().tolist()
        for k, v in enumerate(per_step, start=1):
            sums[f"rollout/{k}"] += v
            cnts[f"rollout/{k}"] += 1
            sums[f"copy/{k}"] += float((video_f[:, 0].float() - video_f[:, k].float()).abs().mean())
            cnts[f"copy/{k}"] += 1
    return {k: sums[k] / cnts[k] for k in sorted(sums, key=lambda s: (s.split("/")[0], int(s.split("/")[1])
                                                                      if "/" in s else 0))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="converted dataset root with train/ and val/ (convert_nero_mcap.py)")
    p.add_argument("--model-dir", default="../models/wm-scaling-1b-norms")
    p.add_argument("--weights", default="cooldown_1b_300k.pth.tar")
    p.add_argument("--encoder", default="../models/vjepa2_1_vitG_384_target_only.pt", help="V-JEPA 2.1 ViT-G/384")
    p.add_argument("--out", required=True)
    p.add_argument("--embodiment", default="franka", help="embodiment slot to finetune: 7-D xyz+euler+gripper deltas")
    p.add_argument("--view-id", type=int, default=3, help="camera identity (3 = front, as AgileX/1X front cameras)")
    p.add_argument("--fps", type=float, default=5.0, help="world-model step rate (fastest)")
    p.add_argument("--min-fps", type=float, default=2.5, help="slowest step rate sampled per clip (= --fps: fixed)")
    p.add_argument("--min-length", type=int, default=8, help="shortest clip, in world-model steps")
    p.add_argument("--crop-scale", type=float, default=0.8)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--rollout-steps", type=int, default=10, help="K of the rollout loss (cooldown recipe: 10)")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-clips-per-episode", type=int, default=2)
    p.add_argument("--eval-rollout-steps", type=int, default=8)
    p.add_argument("--no-activation-checkpointing", action="store_true",
                   help="keep every block's activations instead of recomputing them in backward: faster, more VRAM")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--probe-every", type=int, default=0, help="run offline_plan_probe on val/ every N steps (0: off) "
                                                              "and keep the LoRA weights of each probed step")
    p.add_argument("--probe-starts", default="0,0.2,0.4")
    p.add_argument("--probe-max-episodes", type=int, default=None)
    p.add_argument("--probe-subgoal-ahead", type=int, default=2,
                   help="also probe with a subgoal image this many planner steps ahead (0: only the final goal)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    with open(os.path.join(args.out, "finetune_config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    wm = WorldModel.load_pretrained(args.model_dir, load_decoder=False, load_encoder=True, device=device,
                                    weights_filename=args.weights, encoder_path=args.encoder)
    wm.predictor_window_steps, wm.rollout_stop_gradient, wm.train_rollout_prefixes = 1, True, "random"
    wm.rollout_fused_backward, wm.rollout_fused_kv_cache, wm.rollout_steps = True, True, args.rollout_steps
    wm.encoder.eval()
    model = wm.model
    if args.no_activation_checkpointing:
        model.use_activation_checkpointing = False
    emb_id = list(model.embodiment_list).index(args.embodiment)
    wrapped = add_lora(model, args.rank, args.alpha)
    extras = [(n, q) for n, q in model.named_parameters() if n in EXTRA_TRAINABLE]
    for _, q in extras:
        q.requires_grad = True
    lora_params = [q for m in wrapped.values() for q in (m.lora_a, m.lora_b)]
    n_lora, n_extra = sum(q.numel() for q in lora_params), sum(q.numel() for _, q in extras)
    print(f"LoRA r={args.rank} on {len(wrapped)} linears: {n_lora / 1e6:.1f}M params; extras {n_extra / 1e6:.1f}M "
          f"(embodiment {args.embodiment} = id {emb_id}); frozen {sum(q.numel() for q in model.parameters()) / 1e6:.0f}M "
          f"total", flush=True)
    opt = torch.optim.AdamW([{"params": lora_params}, {"params": [q for _, q in extras]}], lr=args.lr,
                            weight_decay=0.0, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * (
        0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / max(1, args.steps))))))

    # fixed validation clips, encoded once
    val_set = make_dataset(os.path.join(args.data, "val"), args, train=False)
    clips = []
    random.seed(1234), np.random.seed(1234), torch.manual_seed(1234)
    for i in range(len(val_set.samples)):
        for _ in range(args.eval_clips_per_episode):
            b = torch.utils.data.default_collate([val_set[i]])
            video, action, state, extrinsics, padding_mask, view_list, dt = to_device(b, device)
            clips.append({"features": encode(wm.encoder, video).cpu(), "action": action.cpu(), "state": state.cpu(),
                          "extrinsics": extrinsics.cpu(), "padding_mask": padding_mask.cpu(),
                          "view_list": view_list.cpu(), "dt": dt.cpu()})
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    print(f"validation: {len(clips)} clips from {len(val_set.samples)} episodes", flush=True)

    def run_eval(step):
        model.eval()
        metrics = evaluate(wm, clips, device, emb_id, args.eval_rollout_steps)
        model.train()
        wm.rollout_steps = args.rollout_steps
        with open(os.path.join(args.out, f"eval_step{step}.json"), "w") as f:
            json.dump(metrics, f, indent=1)
        ks = [k for k in metrics if k.startswith("rollout/")]
        print(f"[eval step {step}] teacher-forced L1 {metrics['teacher_forcing']:.4f} | rollout L1 "
              + " ".join(f"{metrics[k]:.3f}" for k in ks) + " | copy "
              + " ".join(f"{metrics['copy/' + k.split('/')[1]]:.3f}" for k in ks), flush=True)
        return metrics

    probes = {}
    if args.probe_every:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import offline_plan_probe as probe

        # "final": the goal image is the end of the episode (arm above the bin), as in deployment with one goal image.
        # "ahead<N>": a subgoal image, the same episode N planner steps (0.4 s each) after the context frame.
        variants = {"final": ["--starts", args.probe_starts, "--horizons", "1,2,4"]}
        if args.probe_subgoal_ahead:
            variants[f"ahead{args.probe_subgoal_ahead}"] = [
                "--starts", args.probe_starts, "--horizons", "1,2", "--goal-ahead", str(args.probe_subgoal_ahead)]
        for name, argv in variants.items():
            pp = argparse.ArgumentParser()
            probe.add_probe_args(pp)
            pa = pp.parse_args(argv)
            pa.embodiment, pa.view_id, pa.seed, pa.max_episodes = args.embodiment, args.view_id, 0, args.probe_max_episodes
            probes[name] = pa

    # held-out demos that go straight to above the bin and stop (their last frame is a goal image), if listed
    probe_data = os.path.join(args.data, "val_probe")
    if not os.path.isdir(probe_data):
        probe_data = os.path.join(args.data, "val")

    def run_probe(step):
        """What the planner would do from recorded start frames with the weights as they are now."""
        t = time.time()
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
        model.eval()
        os.makedirs(os.path.join(args.out, "probe"), exist_ok=True)
        for name, pa in probes.items():
            summary, rows = probe.run_probe(wm, pa, probe_data, device, verbose=False)
            with open(os.path.join(args.out, "probe", f"{name}_step{step}.json"), "w") as f:
                json.dump({"summary": summary, "args": vars(pa), "episodes": rows}, f, indent=1)
            hs = [int(h) for h in pa.horizons.split(",")]
            with open(os.path.join(args.out, "probe_curve.jsonl"), "a") as f:
                for start, part in summary.get("by_start", {"all": summary}).items():
                    line = {"step": step, "goal": name, "start": start}
                    for h in hs:
                        line.update({f"H{h}/{k}": v for k, v in probe.headline(part, h).items()
                                     if k not in ("n", "sweep_horizon") and (h == hs[-1] or not k.startswith("cem"))})
                    f.write(json.dumps(line) + "\n")
                    cem = {k.split("/")[1]: v for k, v in line.items() if "/cem" in k}
                    print(f"[probe step {step} goal {name} start {start}] up beats bin "
                          + " ".join(f"{line[f'H{h}/up_beats_towards_bin_fraction']:.2f}" for h in hs) + " | up-bin "
                          + " ".join(f"{line[f'H{h}/up_minus_towards_bin']:+.4f}" for h in hs) + " | demo rank "
                          + " ".join(f"{line[f'H{h}/median_demo_rank_of_25']:.0f}" for h in hs)
                          + f" | CEM up {cem['cem_first_action_upward_fraction']:.2f} cos to demo "
                          f"{cem['cem_cos_to_demo_first_action']:+.2f}", flush=True)
        model.train()
        random.setstate(rng[0]), np.random.set_state(rng[1]), torch.set_rng_state(rng[2])
        torch.cuda.set_rng_state(rng[3])
        print(f"[probe step {step}] {time.time() - t:.0f} s", flush=True)

    def save(step, name="lora.pth"):
        torch.save({"lora": {n: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()} for n, m in
                             wrapped.items()}, "extras": {n: q.detach().cpu() for n, q in extras},
                    "rank": args.rank, "alpha": args.alpha, "step": step, "args": vars(args)},
                   os.path.join(args.out, name))

    run_eval(0)
    if args.probe_every:
        run_probe(0)
    train_set = make_dataset(os.path.join(args.data, "train"), args, train=True)
    sampler = torch.utils.data.RandomSampler(train_set, replacement=True, num_samples=args.steps * args.batch_size)
    loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                                         num_workers=args.workers, drop_last=True, persistent_workers=False,
                                         worker_init_fn=lambda w: np.random.seed(args.seed * 1000 + w))
    print(f"training: {len(train_set.samples)} episodes, {args.steps} steps x batch {args.batch_size}", flush=True)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    emb_ids = torch.full((args.batch_size,), emb_id, device=device)
    log = open(os.path.join(args.out, "train_log.jsonl"), "a")
    t0, window = time.time(), defaultdict(list)
    t_prev = time.time()
    for step, batch in enumerate(loader, start=1):
        t_data = time.time() - t_prev
        video, action, state, extrinsics, padding_mask, view_list, dt = to_device(batch, device)
        video_f = encode(wm.encoder, video).to(DTYPE)
        torch.cuda.synchronize()
        t_enc = time.time() - t_prev - t_data
        if wm.encoder_layernorm:
            video_f = F.layer_norm(video_f, (video_f.size(-1),))
        stats = train_step(wm, video_f, action, state, extrinsics, padding_mask, view_list, dt, emb_ids,
                           args.rollout_steps)
        stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(lora_params + [q for _, q in extras], 1.0))
        opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        stats.update(data_s=t_data, encoder_s=t_enc, predictor_s=time.time() - t_prev - t_data - t_enc)
        t_prev = time.time()
        stats.update(step=step, lr=sched.get_last_lr()[0], peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                     reserved_gib=torch.cuda.max_memory_reserved() / 2**30, seconds=time.time() - t0)
        log.write(json.dumps(stats) + "\n"), log.flush()
        for k in ("tf_l1", "rollout_l1", "grad_norm"):
            window[k].append(stats[k])
        if step % 25 == 0 or step == 1:
            print(f"step {step}/{args.steps} tf {np.mean(window['tf_l1']):.4f} rollout "
                  f"{np.mean(window['rollout_l1']):.4f} gnorm {np.mean(window['grad_norm']):.2f} lr {stats['lr']:.1e} "
                  f"peak {stats['peak_gib']:.1f} GiB (reserved {stats['reserved_gib']:.1f}) "
                  f"{(time.time() - t0) / step:.2f} s/step", flush=True)
            window.clear()
        if step % args.eval_every == 0 or step == args.steps:
            run_eval(step)
            save(step)
        if args.probe_every and (step % args.probe_every == 0 or step == args.steps):
            run_probe(step)
            save(step, f"lora_step{step}.pth")

    merged = os.path.join(args.out, "merged")
    os.makedirs(merged, exist_ok=True)
    torch.save({"model": merged_state_dict(model, wrapped), "epoch": 0}, os.path.join(merged, "world_model.pth.tar"))
    with open(os.path.join(args.model_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(merged, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    link = os.path.join(merged, "encoder.pth.tar")
    if not os.path.lexists(link):
        os.symlink(os.path.realpath(args.encoder), link)
    print(f"done: adapter {args.out}/lora.pth, merged model {merged}", flush=True)


if __name__ == "__main__":
    main()
