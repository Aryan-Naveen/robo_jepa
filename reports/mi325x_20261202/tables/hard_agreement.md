
N = 128, M = 32, elites k = 4 (300 groups)

| draft | Spearman | 1B's elites kept | 1B's best kept | elites kept, per-episode difference to 22m released | 95% interval | improves |
|---|---|---|---|---|---|---|
| 22m released | 0.631 | 0.732 | 0.763 |  |  |  |
| 22m distilled (feat) | 0.780 | 0.799 | 0.813 | +0.071 (25 episodes) | +0.023 to +0.122 | yes |
| 22m distilled (hfeat) | 0.920 | 0.978 | 0.980 | +0.237 (25 episodes) | +0.194 to +0.283 | yes |
| 22m distilled (hfeat_b16) | 0.920 | 0.980 | 0.987 | +0.239 (25 episodes) | +0.196 to +0.285 | yes |
| 22m distilled (hfeat_hi) | 0.919 | 0.971 | 0.973 | +0.233 (25 episodes) | +0.191 to +0.275 | yes |
| 22m distilled (hfeat_init) | 0.922 | 0.975 | 0.983 | +0.234 (25 episodes) | +0.190 to +0.280 | yes |
| 22m distilled (hfeat_s500) | 0.763 | 0.873 | 0.877 | +0.138 (25 episodes) | +0.093 to +0.184 | yes |
| 22m distilled (hscore) | 0.641 | 0.620 | 0.630 | -0.110 (25 episodes) | -0.204 to -0.023 | no |
| 22m distilled (hscore_rank) | 0.667 | 0.715 | 0.700 | -0.011 (25 episodes) | -0.118 to +0.094 | no |
| 50m released | 0.766 | 0.853 | 0.870 | +0.118 (25 episodes) | +0.078 to +0.161 | yes |
| 100m released | 0.784 | 0.871 | 0.900 | +0.139 (25 episodes) | +0.111 to +0.171 | yes |
| 300m released | 0.906 | 0.958 | 0.970 | +0.218 (25 episodes) | +0.178 to +0.259 | yes |
