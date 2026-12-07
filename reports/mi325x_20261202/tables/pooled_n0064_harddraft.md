| planner | episodes | reached | mean cm | median cm | planning s / decision | target s | draft s | peak GiB | paired difference to 1B alone (cm) | 95% interval | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1B alone | 150 | 112/150 | 6.1 | 3.0 | 2.20 | 2.22 | 0.00 | 9.9 |  |  |  |
| 22M alone | 150 | 90/150 | 7.0 | 4.4 | 0.37 | 0.35 | 0.00 | 7.8 | +0.9 (n = 150) | -0.1 to +1.9 | undecided |
| 22M distilled on the benchmark, alone | 150 | 114/150 | 6.2 | 3.0 | 0.36 | 0.34 | 0.00 | 7.8 | +0.1 (n = 150) | -0.8 to +0.8 | keeps |
| 22M distilled on the hard setting, alone | 150 | 106/150 | 6.8 | 3.6 | 0.39 | 0.37 | 0.00 | 7.8 | +0.7 (n = 150) | -0.1 to +1.5 | keeps |
| 22M distilled on the hard setting + 1B | 150 | 111/150 | 6.2 | 2.7 | 0.90 | 0.58 | 0.34 | 11.3 | +0.1 (n = 150) | -0.8 to +0.9 | keeps |
| 22M distilled on the hard setting (batch-16 run), alone | 150 | 120/150 | 5.7 | 3.0 | 0.39 | 0.36 | 0.00 | 7.8 | -0.5 (n = 150) | -1.3 to +0.3 | keeps |
| 22M distilled on the hard setting (batch-16 run) + 1B | 150 | 111/150 | 6.1 | 2.7 | 0.93 | 0.59 | 0.35 | 11.3 | -0.0 (n = 150) | -0.9 to +0.9 | keeps |
