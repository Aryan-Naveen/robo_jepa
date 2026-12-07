1b · batch 16 · 4 context frames · horizon 5 · median of 3 rollouts · AMD Instinct MI325X · holdout 128 clips (seed 2026), L1 = mean rollout L1 over steps 1-9

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB | holdout L1 | L1 vs ref |
|---|---|---|---|---|---|---|
| fp16 | 145.4 | 9395 | 6020 | 1951 | 0.23152 | – |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – | – | – |
| w8a8_fused | 148.0 (+1.8%) | 8534 | 6020 | 989 | 0.23564 | +1.780% |
| w8a8_smooth | 147.0 (+1.1%) | 8534 | 6020 | 989 | 0.23272 | +0.520% |
| w8a8_fake | simulated | simulated | simulated | simulated | 0.23568 | +1.800% |
| w8a4_fake | simulated | simulated | simulated | simulated | 0.49962 | +115.805% |
| w8a4_smooth | simulated | simulated | simulated | simulated | 0.41054 | +77.328% |
| quarot_fp | simulated | simulated | simulated | simulated | 0.23155 | +0.016% |
| quarot_w8a8 | simulated | simulated | simulated | simulated | 0.23237 | +0.367% |
| quarot_w8a4 | simulated | simulated | simulated | simulated | 0.34696 | +49.863% |
| quarot_w8a8_kv8 | simulated | simulated | simulated | simulated | 0.23238 | +0.375% |
| quarot_w8a4_kv4 | simulated | simulated | simulated | simulated | 0.35076 | +51.505% |
| quarot_w4a4_kv4 | simulated | simulated | simulated | simulated | 0.38247 | +65.201% |
