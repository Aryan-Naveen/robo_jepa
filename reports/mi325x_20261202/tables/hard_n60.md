| planner | episodes | reached | mean cm | median cm | planning s / decision | target s | draft s | peak GiB | paired difference to 1B alone, N = 128 (cm) | 95% interval | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1B alone, N = 128 | 60 | 33/60 | 9.9 | 3.9 | 31.88 | 31.71 | 0.00 | 17.3 |  |  |  |
| 1B alone, N = 48 | 60 | 23/60 | 14.3 | 8.5 | 11.97 | 11.94 | 0.00 | 17.3 | +4.4 (n = 60) | +0.7 to +8.2 | loses |
| 22M + 1B | 60 | 19/60 | 25.0 | 35.6 | 11.74 | 7.93 | 3.68 | 19.2 | +15.1 (n = 60) | +10.3 to +19.9 | loses |
| 22M alone | 60 | 22/60 | 23.0 | 31.2 | 3.84 | 3.68 | 0.00 | 7.8 | +13.1 (n = 60) | +8.4 to +17.9 | loses |
| distilled 22M + 1B | 60 | 29/60 | 10.7 | 5.8 | 11.60 | 7.89 | 3.58 | 19.2 | +0.7 (n = 60) | -0.9 to +2.5 | keeps |
| distilled 22M alone | 60 | 36/60 | 7.8 | 4.0 | 3.74 | 3.59 | 0.00 | 7.8 | -2.1 (n = 60) | -4.9 to +0.6 | keeps |
| distilled 22M (batch-16 run) + 1B | 60 | 35/60 | 7.7 | 3.9 | 12.09 | 8.23 | 3.72 | 19.2 | -2.2 (n = 60) | -5.3 to +0.7 | keeps |
| distilled 22M (batch-16 run) alone | 60 | 43/60 | 6.7 | 2.0 | 3.86 | 3.70 | 0.00 | 7.8 | -3.2 (n = 60) | -6.4 to +0.1 | keeps |
| distilled 22M (step 500 preview) + 1B | 60 | 41/60 | 8.0 | 2.2 | 11.89 | 8.09 | 3.66 | 19.2 | -2.0 (n = 60) | -4.4 to +0.6 | keeps |
| distilled 22M (step 500 preview) alone | 60 | 29/60 | 9.0 | 5.9 | 3.80 | 3.64 | 0.00 | 7.8 | -0.9 (n = 60) | -3.9 to +2.1 | keeps |
