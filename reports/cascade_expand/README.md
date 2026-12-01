# Spending a cheap draft on a wider search: it fails, and not because of the draft

> **Offline on DROID holdout clips, 2026-11-30.** One RTX PRO 6000 Blackwell, torch 2.7.1+cu128. 22M draft,
> 1B target, 8 clips, N = 64, 4 elites, 10 CEM iterations, horizon 5, 2 context frames. No simulator.
> `experiments/cascade_expand.py`, composing Multy's `experiments/cascade.py`. Raw JSON in [`data/`](data/).

## The idea and why it was worth testing

Multy's `cascade.py` and `cascade_planner.py` run the cascade at a fixed N: the draft scores the N candidates the
target would have scored, the target re-scores the top M, and the saving comes out as time. That shape has a hard
ceiling — a cascade costs `draft + M/N`, so the best possible speedup is `1 / (draft + M/N)`, and at M = 16 of 64
no draft, however free, beats 4x ([`reports/tokencost/`](../tokencost/) measures the same ceiling from the
precision side).

In Slack he described a different use, which neither implementation has: let the draft propose **more**
candidates so the saving buys search breadth at constant time. With a 22M draft at ~0.07 of the target and
M = 16, equal cost buys about 685 candidates instead of 64. This tests that.

**Predicted before running:** a gain peaking around 4-8x expansion, then a non-monotone bend back down by 16x as
selection starts chasing the draft's noise rather than the target's objective. **Both halves were wrong.**

## Measured

| arm | candidates | plan L1 (lower better) | ± sem | s/decision | vs baseline |
|---|---:|---:|---:|---:|---:|
| target N (baseline) | 64 | 0.2649 | 0.0153 | 40.7 | – |
| target 2N | 128 | 0.2632 | 0.0151 | 81.0 | +0.6% at 2.0x cost |
| target 4N | 256 | **0.2613** | 0.0150 | 162.1 | **+1.3% at 4.0x cost** |
| cascade 2N → M=16 | 128 | 0.2684 | 0.0148 | **19.0** | −1.3% at **0.47x cost** |
| cascade 4N → M=16 | 256 | 0.2690 | 0.0154 | 27.8 | −1.5% at 0.68x cost |

Expansion through the draft is flat: 128, 256, 512 and 1024 candidates all land within 1.5% of the baseline
(the 8N and 16N arms are in [`data/22m_1b.json`](data/22m_1b.json)). No arm beats the baseline at equal cost.

## Why it fails: there is nothing to buy

The expansion arms all pass through the draft's filter, so on their own they cannot say whether the draft or the
premise is at fault. The `target 2N` and `target 4N` arms settle it — the target searching the wider pool
**itself**, with no draft involved:

**Quadrupling the search improves the plan by 1.3%, at 4x the cost, against a standard error of 5.8% of the
mean** — measured as latent L1 to the goal frame on DROID clips.

> **Correction, 2026-12-01.** An earlier version of this file read that sentence as "plan quality is essentially
> insensitive to how many candidates CEM draws". That over-claims. Multy has since run the closed-loop version in
> RoboCasa (5 seeds, fast benchmark) and finds 1B at N=32 reaching 17.2 cm mean final distance against 14.3 cm at
> N=128 — a 17% gain from the same 4x widening, on the metric the project actually optimises. His result and this
> one are not in conflict about the world; they are a measurement of how poorly **latent L1 on DROID tracks task
> progress**, which is the same transfer gap Michal reports (rank correlation 0.80 on DROID, 0.26 in the
> simulator). The claim this file supports is the narrow one: on DROID latents, 4x the search buys 1.3%. Whether
> breadth pays in the simulator is answered by Multy's table, and the answer there is yes.

So the draft was never the problem. At matched candidate count its filtering costs only 2.0% (128 candidates) and
2.9% (256) — it is doing its job. The idea fails on its premise: the saving has nothing worth spending it on.

At the time this looked like Multy's simulator ladder (N = 16 → 512, success flat at 1–3/10) reproduced offline
with the 1B target. His newer three-way run says otherwise: widening from N=32 to N=128 moves mean final distance
17.2 → 14.3 cm while success stays 2/5 in every arm. Both can be true — the gain lives in seeds that get closer
without crossing the 5 cm threshold, which a success count hides and a latent L1 on *different data* does not see
either. The lesson is about the metrics, not about search.

## What does work, and it is not ours

**The fixed-N cascade delivers what it was designed to: 2N → M=16 runs at 0.47x the time for a 1.3% quality
change, which is inside the noise.** That is Multy's and Michal's design, and this is the first end-to-end
confirmation of it on real DROID latents — neither of them had run it. The honest headline from this file is a
positive result for their framing and a negative one for the extension.

## Caveats

- 8 clips, sem 0.015 on a 0.265 mean. This detects a 10% effect, not a 2% one. Every number above is individually
  inside the noise; the claim is "no large effect in either direction", not "no effect". The arms are paired —
  identical clips and seeds — so the comparison is tighter than the sem suggests, but not by enough to call 1-3%.
- A few episodes have videos shorter than the 192-frame minimum and were skipped during encoding, so the clip
  pool leans slightly toward longer episodes. All arms see the same clips.
- Offline DROID only. Michal measures that DROID agreement does not transfer to the simulator (rank correlation
  0.80 → 0.26), so nothing here predicts closed-loop behaviour.

## Reproducing

```bash
python -m experiments.cascade_expand --draft 22m --target 1b --models-dir models \
    --holdout-data /path/to/droid_converted --n-clips 8 --cem-iters 10 \
    --expand 2 4 --rescore 16 --oracle --out results/cascade_expand/oracle_22m_1b.json
```

### Getting a DROID holdout dataset from scratch

Four things in the repo block this path; none is in `experiments/`. Worth fixing, since they cost an evening:

1. `scripts/data_processing/convert_droid.py` shells out to `ffprobe`, which is not in `environment.yml` and not
   mentioned in the setup. On Engaging, `module load ffmpeg/5.1.4`.
2. `convert_droid.py` writes `dataset_index.csv` with a single column `path`, but
   `scripts/evals/eval_droid_holdout.py:ensure_metadata()` reads `index["metadata"]` and
   `app/robo_jepa/datasets/droid.py:filter_droid()` reads `s.metadata`. The lab/building filter therefore cannot
   run on a freshly converted dataset. A `metadata` column duplicating `path` satisfies both.
3. Building the encoder calls `torch.hub.load("facebookresearch/vjepa2", ...)` for the *architecture*, so a
   compute node without internet fails even with the weights on disk. `app/robo_jepa/utils.py` has an undocumented
   `VJEPA2_HUB_REPO` override: clone the repo somewhere visible and point at it.
4. Only the raw episodes of the holdout lab are needed. Filtering the DROID manifest to
   `building == "setup room"` gives exactly the 102 episodes the holdout uses; skipping the stereo MP4s and SVO
   files (which `convert_droid.py` says it does not read) brings the download to 12.9 GiB instead of 708 GiB for
   the whole REAL lab.
