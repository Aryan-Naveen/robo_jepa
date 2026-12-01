# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Do synthetic calibration scales actually smooth REAL activations?

The honest problem with judging data-free calibration on synthetic rollouts is that it marks its own homework.
This avoids that: the shipped `experiments/calib/droid_<size>.pt` IS a summary of the real activation
distribution, so we can apply the SYNTHETIC scales to the REAL per-channel magnitudes and see what SmoothQuant
would actually have to quantize.

For each linear, SmoothQuant divides input channel j by s_j, so the per-channel absmax a real deployment sees
becomes a_real / s. The statistic that decides whether per-token int8 is lossy is how peaked that vector is --
`experiments/smoothquant.outlier_summary` calls it max/median. Lower is better; 1.0 would be perfectly flat.

    unsmoothed      : max/median of a_real
    smoothed(droid) : max/median of a_real / s(droid)   <- the ceiling, what Multy ships
    smoothed(synth) : max/median of a_real / s(synth)   <- data-free
    smoothed(scaled): synth stats rescaled by the global median ratio, to separate a uniform
                      magnitude deficit from a per-channel ranking error

    python -m experiments.smoothcheck --model-size 100m --models-dir models --synth results/synth/100m.pt
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
STEPS = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 450, "8b": 300}
# smoothquant.py folds these; mlp.fc2 and predictor_embed have no foldable predecessor
SMOOTHABLE = ("attn.qkv", "attn.q", "attn.kv", "attn.proj", "mlp.fc1", "mlp.fc3", "predictor_proj")


def peak(v):
    return float(v.max() / v.median().clamp(min=1e-8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", required=True, choices=sorted(STEPS))
    p.add_argument("--models-dir", default="models")
    p.add_argument("--synth", required=True)
    p.add_argument("--ref", default=None)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--gain", action="store_true",
                   help="also score a calibration taken straight from the preceding norm's gain |gamma|")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    sys.path.insert(0, str(ROOT))
    from experiments.bench import load
    from experiments.smoothquant import _scales

    size = a.model_size
    ref_path = a.ref or (ROOT / "experiments" / "calib" / f"droid_{size}.pt")
    mdir = Path(a.models_dir) / f"wm-{size}"
    wm, _ = load(mdir, f"cooldown_{size}_{STEPS[size]}k.pth.tar", "none", False, 0.7, None, encoder=False)
    model = wm.transition_model

    syn = torch.load(a.synth, map_location="cpu")
    ref = torch.load(ref_path, map_location="cpu")
    names = [n for n in ref if n in syn and any(k in n for k in SMOOTHABLE)]
    gratio = st.median([float((syn[n] / ref[n].clamp(min=1e-8)).median()) for n in names])
    print(f"{len(names)} smoothable layers;  global median ratio synth/droid = {gratio:.3f}\n")

    def preceding_norm(name):
        """SmoothQuant folds into the op that produces X. Where that op is a norm, its gain IS a per-channel
        scale on the activation, so |gamma| is a calibration statistic that needs no data whatsoever."""
        if name == "predictor_proj":
            return "predictor_norm"
        if name.endswith(("attn.qkv", "attn.q", "attn.kv")):
            return name.rsplit(".", 2)[0] + ".norm1"
        if name.endswith(("mlp.fc1", "mlp.fc3")):
            return name.rsplit(".", 2)[0] + ".norm2"
        return None          # attn.proj (V rows) and mlp.fc2 have no norm in front of them

    rows = []
    for n in names:
        lin = model.get_submodule(n)
        wc = lin.weight.detach().abs().amax(0).float().cpu()
        a_real = ref[n].float()
        s_d = _scales(ref[n], wc, a.alpha).cpu()
        s_s = _scales(syn[n], wc, a.alpha).cpu()
        s_r = _scales(syn[n] / gratio, wc, a.alpha).cpu()
        row = {"layer": n, "unsmoothed": peak(a_real), "droid": peak(a_real / s_d),
               "synth": peak(a_real / s_s), "synth_rescaled": peak(a_real / s_r)}
        nn_ = preceding_norm(n)
        if a.gain and nn_ is not None:
            try:
                gamma = model.get_submodule(nn_).weight.detach().abs().float().cpu()
                if gamma.numel() == a_real.numel():
                    row["gain"] = peak(a_real / _scales(gamma, wc, a.alpha).cpu())
            except AttributeError:
                pass
        rows.append(row)

    def med(k):
        return st.median([r[k] for r in rows])

    print("%10s %12s %10s %10s %14s" % ("", "unsmoothed", "droid", "synth", "synth_rescaled"))
    print("%10s %12.2f %10.2f %10.2f %14.2f" % ("median", med("unsmoothed"), med("droid"),
                                                med("synth"), med("synth_rescaled")))
    print("%10s %12.2f %10.2f %10.2f %14.2f" % ("worst", max(r["unsmoothed"] for r in rows),
                                                max(r["droid"] for r in rows), max(r["synth"] for r in rows),
                                                max(r["synth_rescaled"] for r in rows)))
    g = [r for r in rows if "gain" in r]
    if g:
        mg = lambda k: st.median([r[k] for r in g])
        print("\n%d layers have a norm in front of them (qkv / fc1 / predictor_proj):" % len(g))
        print("%10s %12s %10s %10s %10s" % ("", "unsmoothed", "droid", "synth", "gain|gamma|"))
        print("%10s %12.2f %10.2f %10.2f %10.2f" % ("median", mg("unsmoothed"), mg("droid"),
                                                    mg("synth"), mg("gain")))
        uu, dd, ss, gg = mg("unsmoothed"), mg("droid"), mg("synth"), mg("gain")
        print("  on these layers: synth recovers %.0f%%, gain recovers %.0f%% of droid"
              % (100 * (uu - ss) / (uu - dd), 100 * (uu - gg) / (uu - dd)))
    u, d, s = med("unsmoothed"), med("droid"), med("synth")
    print(f"\nreduction in peakedness, median layer:  droid {u/d:.2f}x   synth {u/s:.2f}x   "
          f"synth recovers {100*(u-s)/(u-d):.0f}% of what droid achieves")
    worse = [r["layer"] for r in rows if r["synth"] > r["unsmoothed"]]
    print(f"layers where synthetic smoothing makes it WORSE than not smoothing: {len(worse)}/{len(rows)}")
    for w in worse[:6]:
        print("   ", w)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"size": size, "global_ratio": gratio, "rows": rows}, indent=1))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
