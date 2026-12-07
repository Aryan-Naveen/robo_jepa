1b · batch 64 · 4 context frames · horizon 5 · median of 20 rollouts · AMD Instinct MI325X

| variant | ms / step | peak GPU MB | KV cache MB | predictor MB |
|---|---|---|---|---|
| fp16 | 455.4 | 29360 | 24080 | 1951 |
| fp16+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
| w8a8_fused | 460.1 (+1.0%) | 28775 | 24080 | 989 |
| w8a8_smooth | 460.8 (+1.2%) | 28775 | 24080 | 989 |
| w8a8_smooth+sage | unavailable: SageAttention kernel does not run here: RuntimeError: PassManager::run failed | – | – | – |
