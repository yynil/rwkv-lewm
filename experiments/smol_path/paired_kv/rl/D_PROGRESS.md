# PushT · Arm D with terminal success reward

[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)

Training or evaluation is in progress. Verified 800 of 2,000 clean evaluation episodes.

![Learning curves and matched evaluations](d.png)

## Training with exploration

D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.

| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 62 | 1,984 | 516,264 | 36.7% | 82.16% | -0.00048 | 0.0658 | 0.2054 | 7.26% | yes |
| Drep-1000 | 62 | 1,984 | 523,566 | 35.2% | 82.60% | -0.00062 | 0.0657 | 0.1938 | 1.68% | yes |
| D-2000 | 63 | 2,016 | 519,858 | 36.3% | 83.74% | -0.00047 | 0.0684 | 0.2038 | 12.45% | yes |
| Drep-2000 | 63 | 2,016 | 524,049 | 31.2% | 83.73% | -0.00066 | 0.0601 | 0.1780 | 2.14% | yes |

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

## Reserved starts · 73000–73099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – | 45/73 | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – | 42/65 | – | – | – |

The primary comparison is D versus SFT at round 96 on the reserved starts, previously used for SFT evaluation. Intervals resample 100 starts 20,000 times and keep both training seeds together. Drep is a separate sensitivity check. Multiple factors changed relative to each prior RL arm.
