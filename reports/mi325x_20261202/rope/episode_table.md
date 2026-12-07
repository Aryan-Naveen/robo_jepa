ObstacleReach, 1B, N = 64, seed 10, --attn sdpa --defer-camera-rendering. `unmodified code` ran in its own job (another GPU); the four modes ran back to back in one job on one GPU.

| code | final distance (m) | distance after every step equals unmodified | planning s | predictor s (143 calls) |
|---|---|---|---|---|
| unmodified code | 0.024117308630791017 | yes | 19.73 | 19.81 |
| off | 0.024117308630791017 | yes | 17.54 | 17.69 |
| tables | 0.024117308630791017 | yes | 13.78 | 13.63 |
| fused | 0.024117308630791017 | yes | 13.28 | 13.04 |
| keys | 0.024117308630791017 | yes | 13.31 | 13.13 |
