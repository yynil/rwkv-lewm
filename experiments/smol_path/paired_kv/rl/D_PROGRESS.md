# PushT · Arm D with terminal success reward

[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)

Training or evaluation is in progress. Verified 0 of 2,000 clean evaluation episodes.

![Learning curves and matched evaluations](d.png)

## Training with exploration

D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.

| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 3 | 96 | 24,679 | 40.6% | 81.54% | -0.00054 | 0.1047 | 0.2912 | 28.41% | yes |
| Drep-1000 | 2 | 64 | 17,657 | 25.0% | 73.32% | -0.00032 | 0.0635 | 0.1795 | 17.44% | yes |
| D-2000 | 3 | 96 | 22,167 | 55.2% | 82.87% | -0.00075 | 0.1495 | 0.4022 | 39.58% | yes |
| Drep-2000 | 4 | 128 | 30,329 | 54.7% | 83.72% | -0.00046 | 0.1429 | 0.3992 | 38.56% | yes |

Value MSE measures fit to the GAE target on the second pass. Brier score and ten-bin expected calibration error (ECE) use predictions before each update, clipped to [0,1] for scoring against episode success. These are decision-weighted training diagnostics. Longer episodes contribute more decisions.

## Fixed starts · 1000–1099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | – | – | 46/71 | – | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | – | – | 44/68 | – | – | – |

## Reserved starts · 73000–73099

Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.

| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – | 45/73 | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – | 42/65 | – | – | – |

The primary comparison is D versus SFT at round 96 on the reserved starts, previously used for SFT evaluation. Intervals resample 100 starts 20,000 times and keep both training seeds together. Drep is a separate sensitivity check. Multiple factors changed relative to each prior RL arm.
