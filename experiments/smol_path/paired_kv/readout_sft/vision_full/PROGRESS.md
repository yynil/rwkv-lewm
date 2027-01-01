# PushT paired imitation learning

[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)

RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.

Verified 13208/160000 SFT updates and 100/4000 closed-loop episodes.

Awaiting the final archive checks.

![Training and closed-loop curves](curves.png)

## Latest durable checkpoints

Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.

| Run | Step | Loss | Clip | Vision grad | World grad | s per batch | Peak GiB |
|---|---|---|---|---|---|---|---|
| E-1000 | 5000 | 0.16115 | 0.0% | 0.762 | 0.000 | 1.914 | 10.87 |
| F-1000 | 1604 | 0.32824 | 0.0% | 1.150 | 0.860 | 5.905 | 11.59 |
| E-2000 | 5000 | 0.15735 | 0.0% | 0.778 | 0.000 | 1.839 | 10.87 |
| F-2000 | 1604 | 0.32975 | 0.0% | 1.162 | 0.848 | 6.045 | 11.59 |

## Fixed starts

Each row covers 100 complete rollouts. Conversion is successful scenes over scenes reaching 90% overlap. Stalls count 24-step stationary periods per eligible scene.

| Step | Seed | Arm | Success | Peak | Conversion | Stall 24 | Slips |
|---|---|---|---|---|---|---|---|
| 5000 | 2000 | A | 3% | 54.8% | 3/15 | 1/12 | 9 |
| 5000 | 2000 | E | 23% | 77.2% | 23/54 | 5/50 | 41 |

Paired differences in percentage points with 95% scene-bootstrap intervals. Both seeds share each resampled scene. Conditional differences use the common 90% subset only.

| Step | Contrast | Success difference | Common 90% pairs | Conditional difference |
|---|---|---|---|---|

## State prediction on the same archived A trials

Forecast horizon is measured in simulator commands. Only trajectories long enough for that horizon enter the denominator. Each pair of errors uses recorded and shuffled controls. H and Z are measured at reset. Latent distances can change scale as weights move.

| Panel | Step | Run | H rank | H energy | Z rank | Z energy |
|---|---|---|---|---|---|---|
| eval | 5000 | E-2000 | 22.047 | 125.136 | 10.587 | 47.659 |

| Panel | Step | Run | Horizon | N | Persistence | Recursive | Shuffled | Direct | Shuffled |
|---|---|---|---|---|---|---|---|---|---|
| eval | 5000 | E-2000 | 5 | 100 | 0.049089 | 0.16788 | 0.1989 | 0.71085 | 0.70216 |
| eval | 5000 | E-2000 | 20 | 100 | 0.29321 | 0.4157 | 0.66568 | 0.55923 | 0.71098 |
| eval | 5000 | E-2000 | 40 | 100 | 0.42911 | 0.56328 | 0.80603 | 0.43815 | 0.47805 |
| eval | 5000 | E-2000 | 80 | 99 | 0.48862 | 0.75765 | 0.92325 | 0.41128 | 0.44434 |
