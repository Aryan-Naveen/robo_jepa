| planner | episodes | reached | mean cm | median cm | planning s / decision | target s | draft s | peak GiB | paired difference to 1B alone (cm) | 95% interval | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1B alone | 30 | 21/30 | 9.5 | 2.9 | 2.24 | 2.26 | 0.00 | 9.9 |  |  |  |
| 1B alone, RoPE fused | 30 | 21/30 | 9.5 | 2.9 | 1.58 | 1.56 | 0.00 | 9.9 | +0.0 (n = 30) | +0.0 to +0.0 | keeps |
| 22M + 1B | 30 | 21/30 | 8.6 | 3.4 | 0.91 | 0.60 | 0.34 | 11.3 | -0.9 (n = 30) | -3.1 to +1.2 | keeps |
| 22M + 1B, RoPE fused | 30 | 21/30 | 8.6 | 3.4 | 0.62 | 0.39 | 0.22 | 11.3 | -0.9 (n = 30) | -3.1 to +1.2 | keeps |
| 50M alone | 30 | 21/30 | 8.2 | 3.1 | 0.50 | 0.49 | 0.00 | 7.9 | -1.3 (n = 30) | -3.5 to +0.7 | keeps |
| 50M alone, RoPE fused | 30 | 21/30 | 8.2 | 3.1 | 0.33 | 0.30 | 0.00 | 7.9 | -1.3 (n = 30) | -3.5 to +0.7 | keeps |
| distilled 22M alone | 30 | 22/30 | 8.8 | 2.4 | 0.36 | 0.34 | 0.00 | 7.8 | -0.7 (n = 30) | -3.2 to +1.8 | keeps |
| distilled 22M alone, RoPE fused | 30 | 22/30 | 8.8 | 2.4 | 0.24 | 0.22 | 0.00 | 7.8 | -0.7 (n = 30) | -3.2 to +1.8 | keeps |
