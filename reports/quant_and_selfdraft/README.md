# Calibration-free quantization, FP8, and a depth self-draft

> **Snapshot, 2026-11-30.** All measurements on one RTX PRO 6000 Blackwell (sm_120, 96 GB),
> torch 2.7.1+cu128. No simulator, no DROID clips and no encoder were used: every number here comes
> from predictor checkpoints alone, on planner-shaped inputs (batch 16, 4 context frames, horizon 5).
> Three questions, three negatives — but each one bounds something the project needs to know.

## 1. Does SmoothQuant actually need DROID data?

`experiments/calib/` ships stats for 100M and 1B only, because they were collected on 64 DROID
holdout clips. That is why `--quant w8a8_smooth` cannot be used at 300M, 2B or 4B at all.
`experiments/synthcalib.py` collects the same per-input-channel absmax from the predictor's own
rollouts instead: layer-normed random latents, settle for a few steps so the model is consuming its
own predictions, then measure. No data of any kind.

Judging that on synthetic activations would mark its own homework, so `experiments/smoothcheck.py`
scores it against **real** magnitudes: the shipped `droid_<size>.pt` *is* a summary of the real
activation distribution, so applying the synthetic scales to it shows the peakedness
(`max/median`, the metric `smoothquant.outlier_summary` uses) that SmoothQuant would really face.

![calibration](y1_calibration.png)

| layers | no smoothing | DROID stats | synthetic | synthetic recovers |
|---|---:|---:|---:|---:|
| all smoothable (43) | 2.68 | 1.37 | 2.11 | 44% |
| norm-fed: qkv / fc1 / predictor_proj (29) | 2.91 | 1.34 | 1.92 | **63%** |
| attn.proj (14) | 2.45 | 1.42 | 2.64 | **worse than not smoothing** |

**Findings.**
- Synthetic absmax is systematically ~2x smaller than DROID in **all 58/58** layers. That part is
  harmless: rescaling to remove it changes the result not at all (2.11 → 2.11), because per-token
  int8 is scale-invariant and `s = max|X|^0.7 / max|W|^0.3` only moves globally. The damage is
  per-channel ranking error, not magnitude.
- It is not undersampling either: 4x more synthetic data (4 seeds, 32 samples, 16 steps) moved
  recovery only 39% → 44%. The gap is **distributional**, and more synthetic data will not close it.
- Where there is a **norm in front of the linear**, it mostly works (63%). Where there is not —
  `attn.proj`, fed by the attention V rows — synthetic smoothing is *worse than leaving the layer
  alone*, on 8 of 14 such layers. That split is decidable from the architecture, so
  "synthetic stats on norm-fed layers, leave attn.proj unsmoothed" is a legitimate data-free recipe.
- A tempting shortcut does **not** work: using the preceding norm's gain `|gamma|` directly as the
  calibration statistic recovers only 9%.

**What it means for the project.** Calibration data matters more than assumed. The shipped stats come
from DROID, but every task evaluation is in RoboCasa, and **that domain shift has never been
measured**. If synthetic-vs-DROID costs 56% of the benefit, DROID-vs-RoboCasa may cost something too.

## 2. FP8: free of calibration, but not free

`experiments/fp8_linear.py` runs the predictor's linears in e4m3, whose exponent absorbs the
persistent channel outliers SmoothQuant exists to cancel — so it needs no calibration data at all.

![fp8](y2_fp8.png)

| | 100M | 1B | rel. error vs fp16 (1B) |
|---|---:|---:|---:|
| isolated GEMMs at planner scale | ~2.0x | ~2.0x | – |
| dynamic scale, eager | 0.89x | 0.95x | 0.187 |
| static scale (+ saturation) | 1.00x | 0.98x | 0.663 |
| inductor-fused | 1.01x | **1.07x** | 0.188 |
| *(int8 + SmoothQuant, Multy)* | – | *1.19x* | *+0.52% DROID L1* |
| *(int8 + SmoothQuant + Sage)* | – | *1.30x* | *+0.53% DROID L1* |

**Findings.**
- FP8 e4m3 reaches ~700 TFLOP/s against fp16's ~350 on the predictor's linear shapes at planner
  scale (18432 rows) — a clean 2x. At 256 rows it is 0.99–1.5x: the GEMMs are too small to matter.
- End to end that 2x almost entirely disappears. In eager mode the amax reduction, the scaled copy
  and the cast are three extra passes over the activations, and they cost more than the GEMM saves.
  Fusing them with inductor recovers it only to 1.07x. This is exactly why `quant.py` compiles
  quantize/GEMM/rescale into a single Triton kernel for int8.
- **The real bound: even fused, 2x on the linears buys only 1.07x overall — so the linear GEMMs are
  not what the predictor step is spending its time on.** Multy's int8 shows the same shape (real int8
  GEMMs, 1.19x end to end), and SageAttention adding a further 0.11x says attention is a bigger share
  than the linears. Any linear-only quantization is working against a low ceiling.
- Accuracy: in a microbenchmark FP8's relative error is **flat at 0.0375 from 1x to 100x outlier
  severity**, where unsmoothed int8 per-token degrades 0.012 → 0.060 — the dynamic-range argument,
  confirmed. But int8+SmoothQuant beats both everywhere (0.017–0.022): FP8's floor is its 3 mantissa
  bits, and no calibration can lower it.
- `torch._scaled_mm` on sm_120 supports **tensorwise scaling only**. Rowwise raises
  "Rowwise scaling is not currently supported on your device" — and with an fp16 `out_dtype` it
  misreports this as a dtype problem, which is worth knowing before chasing it.
- A frozen (static) scale must saturate rather than overflow, or a later activation beyond the
  calibration amax poisons the rollout with inf. Saturating keeps it finite but wrecks accuracy
  (0.66). Static FP8 needs real calibration — which is question 1 again.

**Verdict.** FP8 is dominated by int8+SmoothQuant here on both speed and accuracy. Its one real
advantage, needing no calibration data, is not worth 0.12x of speed and 100x of error.

## 3. Can the target's own first *k* blocks serve as the draft?

The existing candidate-level cascade uses a separate 22M draft and reaches Spearman 0.26 in the
simulator. Two explanations fit that: the draft is a *different model*, or ranking a *converged CEM
population* is intrinsically hard. `experiments/selfdraft.py` removes the first by truncating the
target itself — logit-lens style, layer *k* through the model's existing `predictor_norm` and
`predictor_proj`, so the draft shares every weight with the target.

![selfdraft](y3_selfdraft.png)

**Findings.**
- Scored against **its own** goal, a truncated predictor ranks candidates well: Spearman 0.92 at
  k=10 of 24, 0.96 at k=23.
- Scored against **the planner's fixed goal** — which is what a drop-in draft must do, since the goal
  is an encoded image identical for draft and target — agreement collapses to **≈0 at every depth**,
  including k=23, one block short of full. The draft's chosen candidate lands around rank 119 of 128.
- The right panel says why: the truncated model's predictions sit 0.35–0.84 away from the target's
  output space, and that displacement is candidate-dependent, so it swamps the real cost differences.
  A constant offset could not do this — Spearman is invariant to it.

**Verdict.** Sharing weights with the target is **not sufficient**; a draft must share the target's
*output space*. Without an early-exit head the truncated stream does not, which is precisely what
LayerSkip (arXiv:2404.16710) trains for. Untrained depth truncation is not a viable draft here.

**Honest limitation.** This does not cleanly settle the question it was built for. Depth truncation
fails for a third reason — off-manifold latents — that the 22M draft does not suffer, so it cannot
separate "wrong model" from "converged populations are hard". What it does establish is a constraint
on any future draft design.

## Reproducing

```bash
python -m experiments.synthcalib collect --model-size 100m --models-dir models --out results/synth/100m.pt
python -m experiments.synthcalib compare --synth results/synth/100m.pt --ref experiments/calib/droid_100m.pt
python -m experiments.smoothcheck --model-size 100m --models-dir models --synth results/synth/100m.pt --gain
python -m experiments.fp8_linear  --model-size 1b --models-dir models --fused
python -m experiments.selfdraft   --model-size 300m --models-dir models --population converged
```

Raw JSON for every number above is in [`data/`](data/).
