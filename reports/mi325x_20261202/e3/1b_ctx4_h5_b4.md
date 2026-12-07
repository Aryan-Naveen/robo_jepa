1b · batch 4 · 4 context frames · horizon 5 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 74.9 | 4350 | 1505 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 86.7 (+15.7%) | 3420 | 1505 | 989 |
| w8a8_smooth | 81.6 (+8.9%) | 3420 | 1505 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
