1b · batch 16 · 4 context frames · horizon 5 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 145.3 | 9395 | 6020 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 146.9 (+1.2%) | 8534 | 6020 | 989 |
| w8a8_smooth | 157.7 (+8.6%) | 8534 | 6020 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
