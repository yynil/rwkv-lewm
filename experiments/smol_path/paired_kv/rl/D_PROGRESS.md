# PushT · Arm D with terminal success reward

[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)

All four fits passed the paired checks. Verified 2,000 of 2,000 clean evaluation episodes.

![Learning curves and matched evaluations](d.png)

## Training with exploration

D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.

| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 96 | 3,072 | 801,748 | 34.0% | 78.52% | -0.00096 | 0.0634 | 0.1800 | 4.96% | yes |
| Drep-1000 | 96 | 3,072 | 814,494 | 34.8% | 80.37% | -0.00115 | 0.0643 | 0.1921 | 1.75% | yes |
| D-2000 | 96 | 3,072 | 799,035 | 35.9% | 80.54% | -0.00095 | 0.0661 | 0.1986 | 1.56% | yes |
| Drep-2000 | 96 | 3,072 | 818,368 | 9.8% | 78.60% | -0.00200 | 0.0225 | 0.0653 | 2.77% | yes |

Value MSE measures fit to the GAE target on the second pass. Brier score and ten-bin expected calibration error (ECE) use predictions before each update, clipped to [0,1] for scoring against episode success. These are decision-weighted training diagnostics. Longer episodes contribute more decisions.

## Fixed starts · 1000–1099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | – | – | 46/71 | – | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | – | – | 44/68 | – | – | – |
| 24 | D-1000 | 45/100 | 83.58% | -1 pp | +1.93 pp | 45/73 | 26 | 20 | 19 |
| 24 | Drep-1000 | 40/100 | 84.20% | -6 pp | +2.55 pp | 40/74 | 23 | 23 | 17 |
| 24 | D-2000 | 44/100 | 81.62% | +0 pp | +1.04 pp | 44/74 | 27 | 17 | 17 |
| 24 | Drep-2000 | 46/100 | 83.40% | +2 pp | +2.83 pp | 46/76 | 28 | 16 | 18 |
| 48 | D-1000 | 38/100 | 82.35% | -8 pp | +0.70 pp | 38/70 | 22 | 24 | 16 |
| 48 | Drep-1000 | 43/100 | 81.34% | -3 pp | -0.31 pp | 43/68 | 23 | 23 | 20 |
| 48 | D-2000 | 38/100 | 83.54% | -6 pp | +2.97 pp | 38/68 | 22 | 22 | 16 |
| 48 | Drep-2000 | 40/100 | 84.87% | -4 pp | +4.30 pp | 40/74 | 20 | 24 | 20 |
| 72 | D-1000 | 35/100 | 80.31% | -11 pp | -1.34 pp | 35/70 | 24 | 22 | 11 |
| 72 | Drep-1000 | 31/100 | 80.14% | -15 pp | -1.51 pp | 31/63 | 17 | 29 | 14 |
| 72 | D-2000 | 43/100 | 81.31% | -1 pp | +0.73 pp | 43/69 | 22 | 22 | 21 |
| 72 | Drep-2000 | 31/100 | 84.00% | -13 pp | +3.42 pp | 31/65 | 19 | 25 | 12 |
| 96 | D-1000 | 23/100 | 81.07% | -23 pp | -0.57 pp | 23/60 | 12 | 34 | 11 |
| 96 | Drep-1000 | 30/100 | 82.21% | -16 pp | +0.57 pp | 30/67 | 17 | 29 | 13 |
| 96 | D-2000 | 35/100 | 84.19% | -9 pp | +3.62 pp | 35/71 | 18 | 26 | 17 |
| 96 | Drep-2000 | 14/100 | 78.60% | -30 pp | -1.98 pp | 14/43 | 9 | 35 | 5 |

| Round | Paired contrast | Success change, pp [95%] | Peak change, pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | D minus SFT | -0.50 [-8.50, +7.50] | +1.49 [-2.26, +5.34] |
| 24 | D minus FPO | +9.00 [+0.50, +17.50] | +1.76 [-1.78, +5.36] |
| 24 | D minus PPO | -3.50 [-12.50, +5.50] | +1.67 [-1.52, +4.93] |
| 24 | Drep minus SFT | -2.00 [-10.50, +6.50] | +2.69 [-0.72, +6.10] |
| 48 | D minus SFT | -7.00 [-16.50, +2.50] | +1.83 [-1.75, +5.57] |
| 48 | D minus FPO | -6.00 [-15.50, +3.50] | -0.83 [-3.53, +1.88] |
| 48 | D minus PPO | +0.00 [-9.00, +9.00] | +0.56 [-2.74, +3.83] |
| 48 | Drep minus SFT | -3.50 [-13.00, +6.00] | +2.00 [-1.91, +5.73] |
| 72 | D minus SFT | -6.00 [-14.00, +2.00] | -0.30 [-3.62, +2.88] |
| 72 | D minus FPO | +8.00 [-0.50, +16.00] | -3.32 [-7.39, +0.59] |
| 72 | D minus PPO | +3.00 [-5.00, +11.00] | +0.51 [-2.86, +4.06] |
| 72 | Drep minus SFT | -14.00 [-23.50, -4.50] | +0.96 [-3.05, +5.28] |
| 96 | D minus SFT | -16.00 [-25.00, -7.00] | +1.52 [-2.65, +5.86] |
| 96 | D minus FPO | -8.00 [-17.51, +1.50] | -1.54 [-4.58, +1.38] |
| 96 | D minus PPO | -14.00 [-22.50, -5.50] | +0.90 [-2.56, +4.50] |
| 96 | Drep minus SFT | -23.00 [-31.50, -14.50] | -0.70 [-4.79, +3.56] |

## Reserved starts · 73000–73099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – | 45/73 | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – | 42/65 | – | – | – |
| 96 | D-1000 | 34/100 | 78.51% | -11 pp | -4.04 pp | 34/64 | 18 | 27 | 16 |
| 96 | Drep-1000 | 36/100 | 80.70% | -9 pp | -1.85 pp | 36/64 | 16 | 29 | 20 |
| 96 | D-2000 | 40/100 | 82.98% | -2 pp | +3.48 pp | 40/67 | 19 | 23 | 21 |
| 96 | Drep-2000 | 14/100 | 76.26% | -28 pp | -3.24 pp | 14/32 | 8 | 34 | 6 |

| Round | Paired contrast | Success change, pp [95%] | Peak change, pp [95%] |
| ---: | --- | ---: | ---: |
| 96 | D minus SFT | -6.50 [-15.50, +2.50] | -0.28 [-4.11, +3.58] |
| 96 | D minus FPO | +2.50 [-6.50, +11.50] | -2.20 [-5.90, +1.48] |
| 96 | D minus PPO | -4.50 [-14.00, +5.00] | -2.10 [-5.29, +1.24] |
| 96 | Drep minus SFT | -18.50 [-26.50, -10.50] | -2.55 [-6.60, +1.42] |

The primary comparison is D versus SFT at round 96 on the reserved starts, previously used for SFT evaluation. Intervals resample 100 starts 20,000 times and keep both training seeds together. Drep is a separate sensitivity check. Multiple factors changed relative to each prior RL arm.
