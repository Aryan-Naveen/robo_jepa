| planner | episodes | reached | mean cm | median cm | planning s / decision | target s | draft s | peak GiB | paired difference to 1B alone (cm) | 95% interval | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1B alone | 150 | 112/150 | 6.1 | 3.0 | 2.20 | 2.22 | 0.00 | 9.9 |  |  |  |
| 22M + 1B | 150 | 109/150 | 6.4 | 3.4 | 0.92 | 0.59 | 0.35 | 11.3 | +0.3 (n = 150) | -0.8 to +1.3 | keeps |
| 50M + 1B | 150 | 113/150 | 6.1 | 2.5 | 1.03 | 0.58 | 0.47 | 12.2 | -0.0 (n = 150) | -0.9 to +0.9 | keeps |
| 22M alone | 150 | 90/150 | 7.0 | 4.4 | 0.37 | 0.35 | 0.00 | 7.8 | +0.9 (n = 150) | -0.1 to +1.9 | undecided |
| 50M alone | 150 | 109/150 | 6.5 | 3.0 | 0.48 | 0.46 | 0.00 | 7.9 | +0.4 (n = 150) | -0.6 to +1.4 | keeps |
| distilled 22M + 1B | 150 | 111/150 | 5.9 | 2.6 | 0.89 | 0.57 | 0.34 | 11.3 | -0.2 (n = 150) | -1.2 to +0.7 | keeps |
| distilled 22M alone | 150 | 114/150 | 6.2 | 3.0 | 0.36 | 0.34 | 0.00 | 7.8 | +0.1 (n = 150) | -0.8 to +0.8 | keeps |
| distilled 22M (no 1B in training loop) + 1B | 150 | 111/150 | 5.9 | 2.7 | 0.91 | 0.58 | 0.35 | 11.3 | -0.2 (n = 150) | -1.2 to +0.7 | keeps |
| distilled 22M (no 1B in training loop) alone | 150 | 112/150 | 6.2 | 3.0 | 0.36 | 0.35 | 0.00 | 7.8 | +0.1 (n = 150) | -1.0 to +1.1 | keeps |
| 1B alone at N = 20 | 150 | 86/150 | 7.8 | 4.6 | 0.93 | 0.97 | 0.00 | 9.9 | +1.7 (n = 150) | +0.6 to +2.9 | loses |
