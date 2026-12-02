1b · batch 16 · 2 context frames · horizon 2 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 119.1 | 9373 | 6020 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 119.0 (-0.0%) | 8534 | 6020 | 989 |
| w8a8_smooth | 119.7 (+0.5%) | 8534 | 6020 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
