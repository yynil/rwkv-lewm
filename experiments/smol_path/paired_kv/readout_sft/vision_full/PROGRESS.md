# PushT paired imitation learning

[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)

RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.

Verified 25231/160000 SFT updates and 200/4000 closed-loop episodes.

Awaiting the final archive checks.

![Training and closed-loop curves](curves.png)

## Latest durable checkpoints

Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.

| Run | Step | Loss | Clip | Vision grad | World grad | s per batch | Peak GiB |
|---|---|---|---|---|---|---|---|
| E-1000 | 9619 | 0.07683 | 0.0% | 0.543 | 0.000 | 1.898 | 10.87 |
| F-1000 | 3207 | 0.19372 | 0.0% | 0.697 | 0.619 | 5.874 | 11.59 |
| E-2000 | 10000 | 0.07115 | 0.0% | 0.528 | 0.000 | 1.845 | 10.87 |
| F-2000 | 2405 | 0.24364 | 0.0% | 0.892 | 0.682 | 6.033 | 11.59 |

## Fixed starts

Each row covers 100 complete rollouts. Conversion is successful scenes over scenes reaching 90% overlap. Stalls count 24-step stationary periods per eligible scene.

| Step | Seed | Arm | Success | Peak | Conversion | Stall 24 | Slips |
|---|---|---|---|---|---|---|---|
| 5000 | 1000 | A | 4% | 52.6% | 4/12 | 0/10 | 8 |
| 5000 | 1000 | E | 33% | 79.3% | 33/70 | 13/62 | 46 |
| 5000 | 2000 | A | 3% | 54.8% | 3/15 | 1/12 | 9 |
| 5000 | 2000 | E | 23% | 77.2% | 23/54 | 5/50 | 41 |

Paired differences in percentage points with 95% scene-bootstrap intervals. Both seeds share each resampled scene. Conditional differences use the common 90% subset only.

| Step | Contrast | Success difference | Common 90% pairs | Conditional difference |
|---|---|---|---|---|
| 5000 | E − A | +24.5 [+18.0, +31.5] | 18 | +44.4 [+15.4, +71.4] |

## State prediction on the same archived A trials

Forecast horizon is measured in simulator commands. Only trajectories long enough for that horizon enter the denominator. Each pair of errors uses recorded and shuffled controls. H and Z are measured at reset. Latent distances can change scale as weights move.

| Panel | Step | Run | H rank | H energy | Z rank | Z energy |
|---|---|---|---|---|---|---|
| eval | 5000 | E-1000 | 21.947 | 109.470 | 10.348 | 43.301 |
| eval | 5000 | E-2000 | 22.047 | 125.136 | 10.587 | 47.659 |

| Panel | Step | Run | Horizon | N | Persistence | Recursive | Shuffled | Direct | Shuffled |
|---|---|---|---|---|---|---|---|---|---|
| eval | 5000 | E-1000 | 5 | 100 | 0.035056 | 0.12438 | 0.14463 | 0.7688 | 0.72855 |
| eval | 5000 | E-1000 | 20 | 100 | 0.26206 | 0.36403 | 0.52521 | 0.6131 | 0.66605 |
| eval | 5000 | E-1000 | 40 | 100 | 0.38058 | 0.47687 | 0.6435 | 0.42766 | 0.4427 |
| eval | 5000 | E-1000 | 80 | 99 | 0.46458 | 0.62424 | 0.75127 | 0.38492 | 0.39697 |
| eval | 5000 | E-2000 | 5 | 100 | 0.049089 | 0.16788 | 0.1989 | 0.71085 | 0.70216 |
| eval | 5000 | E-2000 | 20 | 100 | 0.29321 | 0.4157 | 0.66568 | 0.55923 | 0.71098 |
| eval | 5000 | E-2000 | 40 | 100 | 0.42911 | 0.56328 | 0.80603 | 0.43815 | 0.47805 |
| eval | 5000 | E-2000 | 80 | 99 | 0.48862 | 0.75765 | 0.92325 | 0.41128 | 0.44434 |
