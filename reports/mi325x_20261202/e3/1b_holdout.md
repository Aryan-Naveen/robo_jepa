1b · batch 16 · 4 context frames · horizon 5 · median of 20 rollouts · AMD Instinct MI325X · holdout 1024 clips (seed 2026), L1 = mean rollout L1 over steps 1-9

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB | holdout L1 | L1 vs ref |
|---|---|---|---|---|---|---|
| fp16 | 146.9 | 9395 | 6020 | 1951 | 0.23093 | – |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – | – | – |
| w8a8_fused | 148.4 (+1.0%) | 8534 | 6020 | 989 | 0.23511 | +1.809% |
| w8a8_smooth | 148.9 (+1.3%) | 8534 | 6020 | 989 | 0.23215 | +0.527% |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – | – | – |
| w8a8_fake | 228.3 (+55.4%) | 8929 | 6020 | 989 | 0.23513 | +1.815% |
