1b · batch 64 · 2 context frames · horizon 2 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 350.3 | 29275 | 24080 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 355.3 (+1.4%) | 28775 | 24080 | 989 |
| w8a8_smooth | 355.8 (+1.6%) | 28775 | 24080 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
