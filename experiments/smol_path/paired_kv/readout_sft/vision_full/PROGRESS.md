# PushT paired imitation learning

[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)

RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.

Verified 11414/160000 SFT updates and 0/4000 closed-loop episodes.

Awaiting the final archive checks.

![Training and closed-loop curves](curves.png)

## Latest durable checkpoints

Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.

| Run | Step | Loss | Clip | Vision grad | World grad | s per batch | Peak GiB |
|---|---|---|---|---|---|---|---|
| E-1000 | 4810 | 0.17089 | 0.0% | 0.815 | 0.000 | 1.907 | 10.87 |
| F-1000 | 802 | 0.43507 | 8.0% | 3.166 | 2.523 | 5.922 | 11.59 |
| E-2000 | 5000 | 0.15735 | 0.0% | 0.778 | 0.000 | 1.839 | 10.87 |
| F-2000 | 802 | 0.43474 | 8.2% | 3.217 | 2.468 | 6.020 | 11.59 |
