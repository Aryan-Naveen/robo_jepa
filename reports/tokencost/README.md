# Token count vs precision: what a reduced-token self-draft would cost

> **Data-free measurement, 2026-11-30.** One RTX PRO 6000 Blackwell (sm_120, 96 GB), torch 2.7.1+cu128,
> `pi_paris`. No simulator, no DROID, no encoder: `experiments/tokencost.py` times the planner's own
> KV-cached rollout at batch 16, horizon 5, while varying the tokens per frame and the context length.
> Raw JSON in [`data/`](data/).

**The question.** `experiments/fp8_linear.py` measured that a clean 2x on every linear buys 1.07x end to end,
and Multy's report finds about half of step time is unfused elementwise ops and copies rather than matmuls or
attention. Precision only touches the arithmetic; token count touches attention, the KV cache and the
elementwise half together. So: is the token axis the better lever, and is it enough to build a
candidate-level self-draft on — the target's own weights at a reduced token budget scoring all N candidates,
with the full model re-scoring only its best M?

A decision rule was fixed before the run: **the draft must cost less than 0.50 of the full model**, or no M
leaves a saving worth the machinery.

## Measured

| | 300M | 1B |
|---|---:|---:|
| full (2 views, 4 context frames) | 160.7 ms/step | 261.4 ms/step |
| 1 view (half the visual tokens) | 85.2 ms (**1.89x**) | 148.5 ms (**1.76x**) |
| 2 views, context 4 -> 1 | 141.3 ms (1.14x) | 239.8 ms (1.09x) |
| 1 view + context 1 (cheapest draft) | 79.9 ms (2.01x) | 144.5 ms (1.81x) |
| **best draft cost** | **0.50** | **0.55** |

KV cache halves with views (7224 -> 3624 MB at 300M) and does not change with context length: the cache is
allocated for a fixed window and only the filled portion is attended, so shortening the context saves
attention work but no memory. That is why the context axis is worth so little.

## Verdict: drop it as a speculative-decoding scheme

**The criterion fails.** The cheapest draft is 0.55 at 1B and 0.50 at 300M, against a 0.50 bar.

A cascade costs `draft + M/N`. Taking the best draft and M = 16 of 64:

| | end to end |
|---|---:|
| token cascade, 1B | 0.80 -> **1.25x** |
| token cascade, 300M | 0.75 -> 1.34x |
| int8 SmoothQuant + SageAttention, 1B (Multy) | **1.30x** |

At 1B — the size where planning actually dominates — **the cascade is slower than what the team already
ships**, before a single candidate is mis-ranked, and int8 is near-lossless there (Michal measures Spearman
0.997 on DROID and 0.99 inside the simulator). A scheme that is worse on speed *and* adds a fidelity risk is
not worth building. The fidelity half was not run: the cost half already settles it.

## What survives, and it is the more useful half

**Halving the tokens gives 1.76-1.89x, which beats every precision result on this model** — int8+Sage 1.30x,
int8 alone 1.19x, FP8 1.07x. The token axis *is* the better lever, by a clear margin. What fails is the
speculative wrapper around it: `draft + M/N` spends most of the saving buying back the fidelity that the
reduced model gave up.

The straightforward way to collect it is to run the reduced-token model *as the planner*, not as a draft.
Here that means one camera instead of two, which is Multy's own option 3 in `run_time_components.md`, and his
closed-loop numbers suggest it is nearly free in task terms: scoring with the left camera only reaches 18.6 cm
mean final distance against 17.3 cm for the 0.8/0.2 weighting (`FAST_BENCHMARK.md`). That is his to run.

The two levers are close to independent — precision shrinks the arithmetic, tokens shrink the activations —
so int8+Sage on a one-view planner is the combination worth costing, and nobody has measured it.

## Reproducing

```bash
python -m experiments.tokencost --model-size 1b   --model-dir models/wm-1b   --out results/tokencost/1b.json
python -m experiments.tokencost --model-size 300m --model-dir models/wm-300m --out results/tokencost/300m.json
```
