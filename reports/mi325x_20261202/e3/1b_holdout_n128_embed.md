1b · batch 16 · 4 context frames · horizon 5 · median of 3 rollouts · AMD Instinct MI325X · holdout 128 clips (seed 2026), L1 = mean rollout L1 over steps 1-9

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB | holdout L1 | L1 vs ref |
|---|---|---|---|---|---|---|
| fp16 | 149.7 | 9395 | 6020 | 1951 | 0.23152 | – |
| w8a8_smooth_e16 | simulated | simulated | simulated | simulated | 0.23233 | +0.351% |
| quarot_w8a8_e16 | simulated | simulated | simulated | simulated | 0.23196 | +0.193% |
| quarot_w8a8_kv8_e16 | simulated | simulated | simulated | simulated | 0.23198 | +0.200% |
| w8a4_smooth_e8 | simulated | simulated | simulated | simulated | 0.30652 | +32.396% |
| quarot_w8a4_e8 | simulated | simulated | simulated | simulated | 0.26074 | +12.622% |
| quarot_w8a4_kv4_e8 | simulated | simulated | simulated | simulated | 0.26394 | +14.005% |
| quarot_w8a4_e16 | simulated | simulated | simulated | simulated | 0.26058 | +12.555% |
