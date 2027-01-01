# PushT paired imitation learning

[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)

RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.

Verified 40040/160000 SFT updates and 500/4000 closed-loop episodes.

Awaiting the final archive checks.

![Training and closed-loop curves](curves.png)

## Latest durable checkpoints

Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.

| Run | Step | Loss | Clip | Vision grad | World grad | s per batch | Peak GiB |
|---|---|---|---|---|---|---|---|
| E-1000 | 15000 | 0.03636 | 0.0% | 0.439 | 0.000 | 1.909 | 10.87 |
| F-1000 | 5000 | 0.12897 | 0.0% | 0.483 | 0.504 | 5.926 | 11.59 |
| E-2000 | 15230 | 0.03740 | 0.0% | 0.447 | 0.000 | 1.845 | 10.87 |
| F-2000 | 4810 | 0.13217 | 0.0% | 0.506 | 0.517 | 6.037 | 11.59 |

## Fixed starts

Each row covers 100 complete rollouts. Conversion is successful scenes over scenes reaching 90% overlap. Stalls count 24-step stationary periods per eligible scene.

| Step | Seed | Arm | Success | Peak | Conversion | Stall 24 | Slips |
|---|---|---|---|---|---|---|---|
| 5000 | 1000 | A | 4% | 52.6% | 4/12 | 0/10 | 8 |
| 5000 | 1000 | E | 33% | 79.3% | 33/70 | 13/62 | 46 |
| 5000 | 2000 | A | 3% | 54.8% | 3/15 | 1/12 | 9 |
| 5000 | 2000 | E | 23% | 77.2% | 23/54 | 5/50 | 41 |
| 10000 | 1000 | A | 35% | 80.4% | 35/65 | 23/63 | 35 |
| 10000 | 1000 | E | 66% | 90.2% | 66/92 | 17/91 | 61 |
| 10000 | 2000 | A | 28% | 70.1% | 28/54 | 14/51 | 30 |
| 10000 | 2000 | E | 69% | 85.8% | 69/87 | 21/87 | 46 |
| 15000 | 2000 | A | 33% | 79.2% | 33/68 | 23/64 | 42 |
| 15000 | 2000 | E | 76% | 86.4% | 76/89 | 15/89 | 45 |

Paired differences in percentage points with 95% scene-bootstrap intervals. Both seeds share each resampled scene. Conditional differences use the common 90% subset only.

| Step | Contrast | Success difference | Common 90% pairs | Conditional difference |
|---|---|---|---|---|
| 5000 | E − A | +24.5 [+18.0, +31.5] | 18 | +44.4 [+15.4, +71.4] |
| 10000 | E − A | +36.0 [+26.5, +45.0] | 112 | +20.5 [+7.1, +33.1] |

## State prediction on the same archived A trials

Forecast horizon is measured in simulator commands. Only trajectories long enough for that horizon enter the denominator. Each pair of errors uses recorded and shuffled controls. H and Z are measured at reset. Latent distances can change scale as weights move.

| Panel | Step | Run | H rank | H energy | Z rank | Z energy |
|---|---|---|---|---|---|---|
| eval | 5000 | E-1000 | 21.947 | 109.470 | 10.348 | 43.301 |
| eval | 5000 | E-2000 | 22.047 | 125.136 | 10.587 | 47.659 |
| eval | 10000 | E-1000 | 24.214 | 108.090 | 10.691 | 43.095 |
| eval | 10000 | E-2000 | 25.885 | 124.027 | 12.629 | 45.814 |
| eval | 15000 | E-2000 | 26.490 | 125.440 | 12.490 | 45.856 |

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
| eval | 10000 | E-1000 | 5 | 100 | 0.041872 | 0.12288 | 0.14569 | 0.74526 | 0.75063 |
| eval | 10000 | E-1000 | 20 | 100 | 0.30895 | 0.37594 | 0.57455 | 0.60194 | 0.70374 |
| eval | 10000 | E-1000 | 40 | 100 | 0.4128 | 0.46894 | 0.66633 | 0.43805 | 0.47445 |
| eval | 10000 | E-1000 | 80 | 99 | 0.47688 | 0.61199 | 0.77429 | 0.39659 | 0.41574 |
| eval | 10000 | E-2000 | 5 | 100 | 0.043553 | 0.15868 | 0.18339 | 0.66415 | 0.70255 |
| eval | 10000 | E-2000 | 20 | 100 | 0.26928 | 0.38357 | 0.59839 | 0.57048 | 0.71313 |
| eval | 10000 | E-2000 | 40 | 100 | 0.38872 | 0.49375 | 0.73203 | 0.45457 | 0.49464 |
| eval | 10000 | E-2000 | 80 | 99 | 0.45399 | 0.6971 | 0.91622 | 0.42368 | 0.45574 |
| eval | 15000 | E-2000 | 5 | 100 | 0.045196 | 0.16326 | 0.18837 | 0.67221 | 0.69924 |
| eval | 15000 | E-2000 | 20 | 100 | 0.27885 | 0.40221 | 0.61839 | 0.57829 | 0.7113 |
| eval | 15000 | E-2000 | 40 | 100 | 0.4044 | 0.51658 | 0.76247 | 0.46426 | 0.49986 |
| eval | 15000 | E-2000 | 80 | 99 | 0.46849 | 0.72016 | 0.9245 | 0.44076 | 0.46756 |
