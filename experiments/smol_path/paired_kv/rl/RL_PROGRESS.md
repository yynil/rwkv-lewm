# Hybrid on PushT · Reinforcement learning

[Protocol and code](README.md) · [Supervised baseline](../STUDY40_PROGRESS.md)

![Training and closed-loop metrics](rl.png)

All four runs, 12,288 training episodes and 2,000 evaluation episodes passed the paired checks.

## Training with exploration

Each round collects 32 episodes and updates the policy twice. Actual simulator actions depend on early success. Training success and coverage below use the most recent eight rounds or all available rounds if fewer. The loss and clipping fraction use the second optimizer pass.

| Run | Rounds | Episodes | Actions | Success | Peak coverage | Policy loss | Ratio clipped | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PPO-1000 | 96 | 3,072 | 803,715 | 41.4% | 81.98% | -0.00226 | 4.0% | yes |
| FPO-1000 | 96 | 3,072 | 803,657 | 36.3% | 81.38% | -0.00071 | 0.0% | yes |
| PPO-2000 | 96 | 3,072 | 791,370 | 44.5% | 80.40% | -0.00307 | 3.8% | yes |
| FPO-2000 | 96 | 3,072 | 793,872 | 34.0% | 80.30% | -0.00082 | 0.0% | yes |

The clipped fraction counts decisions whose ratio lies outside [0.8, 1.2]. PPO uses a conditional Gaussian ratio. FPO uses a flow matching proxy. Their loss values have different meanings.

- Seed 1000 matched on the first executed trajectories and on starts and exploration draws through round 96.
- Seed 2000 matched on the first executed trajectories and on starts and exploration draws through round 96.

## Original starts · 1000–1099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | – | – |
| 24 | PPO-1000 | 47/100 | 81.68% | +1.0 pp | +0.04 pp |
| 24 | FPO-1000 | 36/100 | 81.79% | -10.0 pp | +0.15 pp |
| 24 | PPO-2000 | 49/100 | 80.17% | +5.0 pp | -0.41 pp |
| 24 | FPO-2000 | 35/100 | 79.88% | -9.0 pp | -0.69 pp |
| 48 | PPO-1000 | 33/100 | 83.95% | -13.0 pp | +2.30 pp |
| 48 | FPO-1000 | 38/100 | 84.12% | -8.0 pp | +2.47 pp |
| 48 | PPO-2000 | 43/100 | 80.82% | -1.0 pp | +0.24 pp |
| 48 | FPO-2000 | 50/100 | 83.43% | +6.0 pp | +2.86 pp |
| 72 | PPO-1000 | 36/100 | 84.06% | -10.0 pp | +2.41 pp |
| 72 | FPO-1000 | 34/100 | 85.40% | -12.0 pp | +3.75 pp |
| 72 | PPO-2000 | 36/100 | 76.53% | -8.0 pp | -4.04 pp |
| 72 | FPO-2000 | 28/100 | 82.85% | -16.0 pp | +2.27 pp |
| 96 | PPO-1000 | 38/100 | 79.73% | -8.0 pp | -1.92 pp |
| 96 | FPO-1000 | 37/100 | 85.49% | -9.0 pp | +3.84 pp |
| 96 | PPO-2000 | 48/100 | 83.73% | +4.0 pp | +3.16 pp |
| 96 | FPO-2000 | 37/100 | 82.85% | -7.0 pp | +2.27 pp |

| Round | Paired comparison | Success change, pp [95%] | Peak coverage change, pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | PPO minus SFT | +3.00 [-6.00, +12.00] | -0.18 [-3.32, +2.88] |
| 24 | FPO minus SFT | -9.50 [-19.00, +0.00] | -0.27 [-3.75, +3.19] |
| 24 | FPO minus PPO | -12.50 [-21.00, -4.50] | -0.09 [-3.61, +3.38] |
| 48 | PPO minus SFT | -7.00 [-16.00, +2.00] | +1.27 [-2.03, +4.73] |
| 48 | FPO minus SFT | -1.00 [-10.50, +8.00] | +2.67 [-0.70, +6.05] |
| 48 | FPO minus PPO | +6.00 [-3.00, +15.00] | +1.39 [-2.03, +4.76] |
| 72 | PPO minus SFT | -9.00 [-17.50, -0.50] | -0.81 [-4.26, +2.58] |
| 72 | FPO minus SFT | -14.00 [-23.00, -5.50] | +3.01 [-0.61, +6.85] |
| 72 | FPO minus PPO | -5.00 [-13.50, +3.50] | +3.83 [+0.05, +7.91] |
| 96 | PPO minus SFT | -2.00 [-10.00, +6.50] | +0.62 [-2.93, +4.40] |
| 96 | FPO minus SFT | -8.00 [-17.00, +0.50] | +3.06 [-0.85, +7.18] |
| 96 | FPO minus PPO | -6.00 [-15.00, +3.00] | +2.44 [-0.71, +5.71] |

## Reserved starts · 73000–73099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – |
| 96 | PPO-1000 | 43/100 | 84.67% | -2.0 pp | +2.12 pp |
| 96 | FPO-1000 | 28/100 | 83.06% | -17.0 pp | +0.51 pp |
| 96 | PPO-2000 | 40/100 | 81.01% | -2.0 pp | +1.52 pp |
| 96 | FPO-2000 | 41/100 | 82.83% | -1.0 pp | +3.33 pp |

| Round | Paired comparison | Success change, pp [95%] | Peak coverage change, pp [95%] |
| ---: | --- | ---: | ---: |
| 96 | PPO minus SFT | -2.00 [-10.50, +7.00] | +1.82 [-1.22, +4.79] |
| 96 | FPO minus SFT | -9.00 [-18.00, +0.00] | +1.92 [-1.19, +5.12] |
| 96 | FPO minus PPO | -7.00 [-16.50, +2.50] | +0.10 [-2.83, +3.14] |

Round 0 is the corresponding 40,000-step SFT policy. Each clean evaluation predicts 50 actions and executes up to eight per decision, with ten flow steps and no extra exploration noise. A success requires peak coverage above 95%. The reserved starts were previously evaluated during SFT and are excluded from RL training.

Intervals resample the 100 matched starts 20,000 times with both fitted seeds kept together. They describe variation over starts for these fits. The two seeds provide limited evidence about retraining variance. The primary comparison uses the final reserved evaluation.
