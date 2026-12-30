# PushT · Arm D with terminal success reward

[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)

Training or evaluation is in progress. Verified 400 of 2,000 clean evaluation episodes.

![Learning curves and matched evaluations](d.png)

## Training with exploration

D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.

| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 29 | 928 | 242,552 | 37.5% | 82.51% | -0.00043 | 0.0677 | 0.2044 | 5.81% | yes |
| Drep-1000 | 28 | 896 | 236,140 | 36.7% | 82.88% | -0.00040 | 0.0661 | 0.2031 | 6.44% | yes |
| D-2000 | 29 | 928 | 236,663 | 41.4% | 85.69% | -0.00024 | 0.0745 | 0.2237 | 5.16% | yes |
| Drep-2000 | 30 | 960 | 245,950 | 37.5% | 85.84% | -0.00042 | 0.0687 | 0.2104 | 9.39% | yes |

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

| Round | Paired contrast | Success change, pp [95%] | Peak change, pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | D minus SFT | -0.50 [-8.50, +7.50] | +1.49 [-2.26, +5.34] |
| 24 | D minus FPO | +9.00 [+0.50, +17.50] | +1.76 [-1.78, +5.36] |
| 24 | D minus PPO | -3.50 [-12.50, +5.50] | +1.67 [-1.52, +4.93] |
| 24 | Drep minus SFT | -2.00 [-10.50, +6.50] | +2.69 [-0.72, +6.10] |

## Reserved starts · 73000–73099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – | 45/73 | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – | 42/65 | – | – | – |

The primary comparison is D versus SFT at round 96 on the reserved starts, previously used for SFT evaluation. Intervals resample 100 starts 20,000 times and keep both training seeds together. Drep is a separate sensitivity check. Multiple factors changed relative to each prior RL arm.
