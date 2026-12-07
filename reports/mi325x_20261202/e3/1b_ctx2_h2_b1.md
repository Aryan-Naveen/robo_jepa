1b · batch 1 · 2 context frames · horizon 2 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 73.2 | 3102 | 376 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 79.9 (+9.1%) | 2156 | 376 | 989 |
| w8a8_smooth | 81.5 (+11.3%) | 2156 | 376 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
