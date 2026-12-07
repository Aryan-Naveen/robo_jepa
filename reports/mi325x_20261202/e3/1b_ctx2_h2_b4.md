1b · batch 4 · 2 context frames · horizon 2 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 75.0 | 4344 | 1505 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 79.8 (+6.4%) | 3420 | 1505 | 989 |
| w8a8_smooth | 79.8 (+6.3%) | 3420 | 1505 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
