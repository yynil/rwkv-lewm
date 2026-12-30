# Hybrid on PushT · Reinforcement learning

[Protocol and code](README.md) · [Supervised baseline](../STUDY40_PROGRESS.md)

![Training and closed-loop metrics](rl.png)

No completed RL evaluation yet. The first clean comparison is scheduled after round 24.

## Training with exploration

Each round collects 32 episodes and updates the policy twice. Actual simulator actions depend on early success. Training success and coverage below use the most recent eight rounds or all available rounds if fewer. The loss and clipping fraction use the second optimizer pass.

| Run | Rounds | Episodes | Actions | Success | Peak coverage | Policy loss | Ratio clipped | Reload verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PPO-1000 | 2 | 64 | 17,568 | 31.2% | 78.76% | -0.00508 | 4.7% | yes |
| FPO-1000 | 3 | 96 | 26,026 | 31.2% | 80.16% | -0.00039 | 0.0% | yes |
| PPO-2000 | 2 | 64 | 16,106 | 45.3% | 84.83% | -0.00496 | 4.8% | yes |
| FPO-2000 | 4 | 128 | 30,444 | 49.2% | 84.14% | -0.00053 | 0.0% | yes |

The clipped fraction counts decisions whose ratio lies outside [0.8, 1.2]. PPO uses a conditional Gaussian ratio. FPO uses a flow matching proxy. Their loss values have different meanings.

- Seed 1000 matched on the first executed trajectories and on starts and exploration draws through round 2.
- Seed 2000 matched on the first executed trajectories and on starts and exploration draws through round 2.

## Original starts · 1000–1099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | – | – |

## Reserved starts · 73000–73099

| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | – | – |

Round 0 is the corresponding 40,000-step SFT policy. Each clean evaluation predicts 50 actions and executes up to eight per decision, with ten flow steps and no extra exploration noise. A success requires peak coverage above 95%. The reserved starts were previously evaluated during SFT and are excluded from RL training.

Intervals resample the 100 matched starts 20,000 times with both fitted seeds kept together. They describe variation over starts for these fits. The two seeds provide limited evidence about retraining variance. The primary comparison uses the final reserved evaluation.
