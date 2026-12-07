1b · batch 1 · 4 context frames · horizon 5 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 73.1 | 3105 | 376 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 80.0 (+9.3%) | 2156 | 376 | 989 |
| w8a8_smooth | 78.6 (+7.5%) | 2156 | 376 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
