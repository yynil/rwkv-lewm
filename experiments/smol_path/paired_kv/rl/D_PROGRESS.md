# PushT · Arm D with terminal success reward

[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)

Training or evaluation is in progress. Verified 0 of 2,000 clean evaluation episodes.

![Learning curves and matched evaluations](d.png)

## Training with exploration

D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.

| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 10 | 320 | 83,298 | 40.2% | 82.98% | -0.00021 | 0.0833 | 0.2428 | 14.37% | yes |
| Drep-1000 | 10 | 320 | 84,241 | 38.3% | 81.75% | -0.00035 | 0.0783 | 0.2234 | 13.64% | yes |
| D-2000 | 11 | 352 | 87,548 | 40.6% | 86.19% | -0.00025 | 0.0772 | 0.2238 | 10.08% | yes |
| Drep-2000 | 11 | 352 | 88,866 | 37.1% | 82.91% | -0.00025 | 0.0734 | 0.2133 | 11.63% | yes |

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
