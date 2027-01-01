# PushT paired imitation learning

[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)

RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.

Verified 1608/160000 SFT updates and 0/4000 closed-loop episodes.

Awaiting the final archive checks.

![Training and closed-loop curves](curves.png)

## Latest durable checkpoints

Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.

| Run | Step | Loss | Clip | Vision grad | World grad | s per batch | Peak GiB |
|---|---|---|---|---|---|---|---|
| E-1000 | 802 | 0.45889 | 2.6% | 2.961 | 0.000 | 1.923 | 10.87 |
| F-1000 | 2 | 1.82183 | 100.0% | 52.377 | 42.246 | 6.338 | 11.58 |
| E-2000 | 802 | 0.46520 | 5.7% | 3.022 | 0.000 | 1.842 | 10.87 |
| F-2000 | 2 | 1.45255 | 100.0% | 32.485 | 25.400 | 5.179 | 11.58 |
