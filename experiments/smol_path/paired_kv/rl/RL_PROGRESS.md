# Hybrid on PushT · Reinforcement learning

[Protocol and code](README.md) · [Supervised baseline](../STUDY40_PROGRESS.md)

![Training and closed-loop metrics](rl.png)

Training or evaluation is in progress. 200 clean evaluation episodes have been verified.

## Training with exploration

Each round collects 32 episodes and updates the policy twice. Actual simulator actions depend on early success. Training success and coverage below use the most recent eight rounds or all available rounds if fewer. The loss and clipping fraction use the second optimizer pass.

| Run | Rounds | Episodes | Actions | Success | Peak coverage | Policy loss | Ratio clipped | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PPO-1000 | 24 | 768 | 203,015 | 37.1% | 80.98% | -0.00067 | 3.4% | yes |
| FPO-1000 | 35 | 1,120 | 291,141 | 39.1% | 78.70% | -0.00024 | 0.0% | yes |
| PPO-2000 | 24 | 768 | 196,537 | 44.1% | 84.39% | -0.00233 | 3.9% | yes |
| FPO-2000 | 36 | 1,152 | 294,381 | 51.2% | 85.16% | -0.00022 | 0.0% | yes |

The clipped fraction counts decisions whose ratio lies outside [0.8, 1.2]. PPO uses a conditional Gaussian ratio. FPO uses a flow matching proxy. Their loss values have different meanings.

- Seed 1000 matched on the first executed trajectories and on starts and exploration draws through round 24.
- Seed 2000 matched on the first executed trajectories and on starts and exploration draws through round 24.

## Original starts · 1000–1099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | – | – |
| 24 | FPO-1000 | 36/100 | 81.79% | -10.0 pp | +0.15 pp |
| 24 | FPO-2000 | 35/100 | 79.88% | -9.0 pp | -0.69 pp |

| Round | Paired comparison | Success change, pp [95%] | Peak coverage change, pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | FPO minus SFT | -9.50 [-19.00, +0.00] | -0.27 [-3.75, +3.19] |

## Reserved starts · 73000–73099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – |

Round 0 is the corresponding 40,000-step SFT policy. Each clean evaluation predicts 50 actions and executes up to eight per decision, with ten flow steps and no extra exploration noise. A success requires peak coverage above 95%. The reserved starts were previously evaluated during SFT and are excluded from RL training.

Intervals resample the 100 matched starts 20,000 times with both fitted seeds kept together. They describe variation over starts for these fits. The two seeds provide limited evidence about retraining variance. The primary comparison uses the final reserved evaluation.
