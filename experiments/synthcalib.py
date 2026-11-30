# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Data-free SmoothQuant calibration: activation stats from the predictor's own rollouts.

`experiments/calib/droid_<size>.pt` ships for 100m and 1b only, because those stats were collected on 64 DROID
holdout clips. That is why `--quant w8a8_smooth` cannot be used at 300m, 2b or 4b at all. This asks whether the
dataset is necessary.

Method: build a planner-shaped state from layer-normed random latents (the encoder is layer-normed, config
`encoder_layernorm: true`, so the first moment of the real input distribution is known), roll the predictor
forward `--settle` steps so it is consuming its own predictions rather than noise, then collect exactly the
statistic `experiments/smoothquant.collect_act_stats` collects over the next `--steps`. No encoder, no dataset,
no simulator.

Validation needs no data either: `compare` puts the synthetic stats against the shipped DROID ones for 100m and
1b, per layer. If they agree, every model size becomes quantizable immediately.

    python -m experiments.synthcalib collect --model-size 100m --models-dir models --out results/synth/100m.pt
    python -m experiments.synthcalib compare --synth results/synth/100m.pt --ref experiments/calib/droid_100m.pt
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

STEPS = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 450, "8b": 300}


def _spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean(); rb = rb - rb.mean()
    d = (ra.norm() * rb.norm()).clamp(min=1e-12)
    return float((ra @ rb) / d)


def _pearson(a, b):
    a = a.float(); b = b.float()
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-12))


def synth_state(wm, samples, ctx_frames, seed=0, views=2, embodiment_id=2, proprio_dim=7, layernorm=True):
    """planner-shaped state, like experiments/bench.planner_state but with layer-normed features."""
    from app.robo_jepa.world_model import WorldModelState
    g = torch.Generator().manual_seed(seed)
    tm = wm.transition_model
    feats = torch.randn(1, ctx_frames, views, tm.grid_height, tm.grid_width, 1664, generator=g)
    if layernorm:
        feats = torch.nn.functional.layer_norm(feats, (1664,))
    poses = torch.randn(1, ctx_frames, proprio_dim, generator=g) * 0.1
    meta = dict(view_map=torch.tensor([[0, 2][:views]]), embodiment_ids=torch.tensor([[embodiment_id]]))
    st = WorldModelState.from_features(features=feats[:, :1], states=poses[:, :1], **meta).to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for k in range(1, ctx_frames):
            _, st = wm.step(torch.randn(1, 1, 7, generator=g) * 0.05, st, no_grad=True, device="cuda",
                            use_cache=True)
            st.features, st.states = feats[:, k:k + 1].to("cuda"), poses[:, k:k + 1].to("cuda")
    return st.repeat(samples)


@torch.no_grad()
def _roll(wm, state, actions):
    hist = state
    norms = []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for h in range(actions.shape[1]):
            _, hist = wm.step(actions[:, h:h + 1], hist, no_grad=True, device="cuda", use_cache=True)
            f = hist.features.float()
            norms.append((float(f.norm(dim=-1).mean()), float(f.std())))
    return hist, norms


def collect(args):
    sys.path.insert(0, str(ROOT))
    from experiments.bench import load
    from experiments.smoothquant import collect_act_stats, outlier_summary

    size = args.model_size
    mdir = Path(args.models_dir) / f"wm-{size}"
    weights = f"cooldown_{size}_{STEPS[size]}k.pth.tar"
    print(f"loading {mdir}/{weights}", flush=True)
    wm, _ = load(mdir, weights, "none", False, 0.7, None, encoder=False)

    g = torch.Generator().manual_seed(args.seed)
    state = synth_state(wm, args.samples, args.ctx_frames, seed=args.seed, layernorm=not args.raw)

    # settle: let the predictor consume its own predictions before anything is measured
    settle_act = torch.randn(args.samples, args.settle, 7, generator=g) * 0.05
    settle_act[..., 3:] = 0
    state, norms = _roll(wm, state, settle_act)
    print("settle rollout (mean per-token latent norm, std) per step:", flush=True)
    for i, (n, s) in enumerate(norms, 1):
        print(f"  step {i}: norm {n:8.3f}  std {s:7.4f}", flush=True)
    if norms[-1][1] < 0.2 * norms[0][1]:
        print("WARNING: latent std collapsed during settle; stats are unlikely to be representative", flush=True)

    meas_act = torch.randn(args.samples, args.steps, 7, generator=g) * 0.05
    meas_act[..., 3:] = 0
    holder = {}

    def run():
        holder["out"], holder["norms"] = _roll(wm, state, meas_act)

    stats = collect_act_stats(wm.transition_model, run)
    print(f"collected {len(stats)} linear layers", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, out)
    summ = outlier_summary(stats)
    mo = sorted(((v["max_over_median"], k) for k, v in summ.items()), reverse=True)[:5]
    print("top layers by max/median channel absmax (how outlier-dominated they are):")
    for v, k in mo:
        print(f"  {v:9.1f}  {k}")
    print(f"saved {out}")


def compare(args):
    syn = torch.load(args.synth, map_location="cpu")
    ref = torch.load(args.ref, map_location="cpu")
    keys = [k for k in ref if k in syn and syn[k].shape == ref[k].shape]
    missing = [k for k in ref if k not in syn]
    print(f"{len(keys)} layers matched, {len(missing)} in ref but not synth, "
          f"{len([k for k in syn if k not in ref])} in synth but not ref\n")
    rows = []
    for k in keys:
        a, b = syn[k].float(), ref[k].float()
        r = (a / b.clamp(min=1e-8))
        rows.append({"layer": k, "spearman": _spearman(a, b), "pearson": _pearson(a, b),
                     "ratio_median": float(r.median()), "ratio_p10": float(r.quantile(0.10)),
                     "ratio_p90": float(r.quantile(0.90)),
                     "top8_overlap": len(set(a.topk(8).indices.tolist()) & set(b.topk(8).indices.tolist())) / 8.0})
    sp = torch.tensor([x["spearman"] for x in rows])
    pe = torch.tensor([x["pearson"] for x in rows])
    ov = torch.tensor([x["top8_overlap"] for x in rows])
    print(f"{'spearman':>22}  {'pearson':>8}  {'top8':>5}  layer")
    for x in sorted(rows, key=lambda z: z["spearman"])[:10]:
        print(f"{x['spearman']:22.4f}  {x['pearson']:8.4f}  {x['top8_overlap']:5.2f}  {x['layer']}  (worst)")
    print()
    for name, t in (("spearman", sp), ("pearson", pe), ("top-8 channel overlap", ov)):
        print(f"{name:>22}: median {t.median():.4f}  mean {t.mean():.4f}  min {t.min():.4f}  "
              f"frac>=0.9 {(t >= 0.9).float().mean():.2f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {args.json}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model-size", required=True, choices=sorted(STEPS))
    c.add_argument("--models-dir", default="models")
    c.add_argument("--out", required=True)
    c.add_argument("--samples", type=int, default=16)
    c.add_argument("--ctx-frames", type=int, default=4)
    c.add_argument("--settle", type=int, default=4)
    c.add_argument("--steps", type=int, default=9)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--raw", action="store_true", help="plain randn features instead of layer-normed")
    c.set_defaults(fn=collect)
    m = sub.add_parser("compare")
    m.add_argument("--synth", required=True)
    m.add_argument("--ref", required=True)
    m.add_argument("--json", default=None)
    m.set_defaults(fn=compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
