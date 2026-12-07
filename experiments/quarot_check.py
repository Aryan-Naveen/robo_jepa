# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""QuaRot on a released checkpoint: do the rotations alone (no quantization) leave the predictor's outputs unchanged?

    python -m experiments.quarot_check --model-size 1b --out outputs/e3/quarot/1b_function.json

Three KV-cached steps (one observed frame, then predicted frames fed back) on fixed random inputs, without autocast,
once in fp32 and once in fp64: the difference between the released and the rotated predictor should be rounding
error of the working precision (the unit test experiments/tests/test_e3_quarot.py proves the same on a toy model).
"""

import argparse
import json
from pathlib import Path

import torch

from .runner import STEPS


def rollout(wm, feats, poses, acts, device):
    from app.robo_jepa.world_model import WorldModelState
    b = feats.shape[0]
    state = WorldModelState.from_features(features=feats[:, :1], states=poses[:, :1],
                                          view_map=torch.tensor([[0, 2]] * b, device=device),
                                          embodiment_ids=torch.tensor([[2]] * b, device=device))
    outs = []
    for k in range(acts.shape[1]):
        out, state = wm.step(acts[:, k:k + 1], state, no_grad=True, device=device, use_cache=True)
        outs.append(out)
    return torch.cat(outs, 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-size", choices=STEPS, default="1b")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--device", default="cpu", help="cpu by default: the ROCm attention kernels exist for half "
                                                   "precision only, not for the fp32 / fp64 this check needs")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from app.robo_jepa.world_model import WorldModel
    from . import quarot
    torch.set_grad_enabled(False)
    device = a.device
    results = {}
    for name, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        quarot.remove()
        wm = WorldModel.load_pretrained(str(a.models_dir / f"wm-scaling-{a.model_size}-norms"),
                                        weights_filename=f"cooldown_{a.model_size}_{STEPS[a.model_size]}.pth.tar",
                                        load_decoder=False, load_encoder=False, device="cpu")
        wm.eval()
        tm = wm.transition_model
        g = torch.Generator().manual_seed(0)
        feats = torch.randn(a.batch_size, 1, 2, tm.grid_height, tm.grid_width, tm.predictor_embed.in_features, generator=g)
        poses = torch.randn(a.batch_size, 1, 7, generator=g) * 0.1
        acts = torch.randn(a.batch_size, 3, 7, generator=g) * 0.05
        acts[..., 3:] = 0  # translation-only actions, as the planner sends
        feats, poses, acts = (t.to(device, dtype) for t in (feats, poses, acts))
        try:
            wm.to(device)
            tm.to(dtype=dtype)
            ref = rollout(wm, feats, poses, acts, device)
            info = quarot.rotate(tm)
            out = rollout(wm, feats, poses, acts, device)
            results[name] = {"output_dtype": str(out.dtype), "max_abs_difference": float((out - ref).abs().max()),
                             "relative_l1_difference": float((out - ref).abs().mean() / ref.abs().mean()),
                             "output_abs_mean": float(ref.abs().mean()), **info}
        except Exception as exc:  # noqa: BLE001  a precision the model code cannot run in is a result, not a crash
            results[name] = {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"}
        print(name, json.dumps(results[name]), flush=True)
        del wm
    quarot.remove()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model_size, "batch_size": a.batch_size, "steps": 3, "device": device,
                                 "results": results}, indent=2) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
