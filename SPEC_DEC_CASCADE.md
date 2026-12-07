# Draft-model cascade for CEM

In each CEM iteration, a small draft model scores every candidate. The big target model then re-scores only the
draft's top M, and elites are chosen from the target's scores. This is speculative decoding at the candidate level:
the draft only filters out candidates, and every decision still uses the target's scores. The options are documented
in [experiments/README.md](experiments/README.md).

## Setup

- Fast ObstacleReach benchmark ([FAST_BENCHMARK.md](FAST_BENCHMARK.md)): Toaster, 16 steps, horizon 5, CEM 5+3,
  running cost, view weights 0.8/0.2, 5 trials (seeds 0–4).
- Target: 1B. Draft: 100M.
- Both models use int8 SmoothQuant and 8-bit SageAttention. The draft uses its own `experiments/calib/droid_100m.pt`.

```bash
FAST="--task obstacle_reach --model-size 1b --obstacle-class Toaster --reach-min-distance 0.15 --planning-steps 16 \
  --horizon 5 --cem-iterations 5 --later-cem-iterations 3 --trials 5 --maxnorm 0.1 --init-std 0.1 --running-cost \
  --view-weights 0.8 0.2 --quant w8a8_smooth --attn sage"
python -m experiments run $FAST --samples 32  --output results/fast_1b/n0032
python -m experiments run $FAST --model-size 100m --samples 32  --output results/fast_100m/n0032
python -m experiments run $FAST --model-size 100m --samples 128 --output results/fast_100m/n0128
python -m experiments run $FAST --samples 128 --cascade-draft 100m --rescore 32 --output results/fast_cascade_1b_100m_m32/n0128
python -m experiments run $FAST --samples 128 --output results/fast_1b/n0128
```

## Results

| run | success | mean final distance | per seed (cm) | planning s/decision | min/episode | whole run |
|---|---|---|---|---|---|---|
| 100M, N=32 | 2/5 | 17.6 cm | 0.8, 2.0, 32.7, 36.8, 15.8 | 2.9 s | 2.8 | ~14 min |
| 100M, N=128 | 2/5 | 16.8 cm | 0.7, 1.2, 33.2, 33.9, 14.8 | 11.5 s | 5.1 | ~26 min |
| 1B, N=32 | 2/5 | 17.2 cm | 1.3, 0.8, 32.2, 37.2, 14.5 | 11.0 s | 5.2 | ~26 min |
| **cascade: 100M scores 128, 1B re-scores top 32** | 2/5 | **14.2 cm** | 0.6, 0.5, 27.7, 28.6, 13.8 | **22.4 s** | 8.3 | ~42 min |
| 1B, N=128 | 2/5 | 14.3 cm | 0.8, 0.2, 27.6, 28.6, 14.5 | 43.6 s | ~14 | ~70 min |

- **The cascade matches 1B at N=128.** Each seed's final distance is within 0.7 cm, and the hard seeds 2 and 3 end at
  the same place. Filtering with the draft cost no measurable quality.
- **Planning is 1.95× faster than 1B at N=128.** In the cascade, 1B spends the same time as at N=32 (11.0 s), and the
  draft adds 11.4 s.
- **100M alone is worse, but only on the hard seeds.** At N=128 it costs the same as the cascade's draft (11.5 s)
  and ends at 16.8 cm, versus 14.2 cm for the cascade. The gap comes from seeds 2 and 3 (33–34 cm vs 28–29 cm). On
  seeds 0, 1 and 4, all five runs end within about 2 cm of each other. More samples help 100M less than 1B
  (17.6 → 16.8 cm vs 17.2 → 14.3 cm).
- **A bigger candidate pool helps.** Going from N=32 to N=128 cuts the mean distance from 17.2 to 14.3 cm, and the
  cascade keeps that gain for about half the cost.

## Caveats and next steps

- Five seeds and an unchanged success rate (2/5 in every run) make the gains suggestive, not conclusive.
- The draft is now half of the cascade's planning time. Per candidate, 100M is only about 4× cheaper than 1B, so the
  draft is the next thing to speed up. Options: a smaller draft (50M), a smaller pool, or running the draft only in
  some CEM iterations.
- Other ideas: rescore fewer candidates (16), or use more elites (currently 4).
