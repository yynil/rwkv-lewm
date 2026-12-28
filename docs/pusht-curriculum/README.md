# PushT · Full Attention, RWKV-v7 and Hybrid 3:1

[Training and evaluation protocol](../../experiments/curriculum/README.md) · single seed 3072

The simulator bank contains 1536 continuous training trajectories of 256 steps and 111 held-out trajectories of 512 steps. The splits use disjoint start families. The CPU checks passed for gradient continuity, rollout replay, complete data coverage, simulator resets and report generation. Each world transition represents five primitive actions.

**4 / 264 paired optimizer updates** · epoch 1/10 · 64 steps per window

Means over the latest 4 updates in this stage. Timing is per model. Memory is the maximum allocated during this interval.

| Model | Loss | One-step MSE | AR16 | AR64 | Grad > 1 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1.27699 | 0.23446 | 0.15326 | 0.15195 | 100.0% | 59.55 | 2597 |
| RWKV | 1.27578 | 0.23488 | 0.15367 | 0.15400 | 100.0% | 94.68 | 2591 |
| Hybrid | 1.27721 | 0.23477 | 0.15382 | 0.15545 | 100.0% | 86.01 | 2591 |

![Training curves](training.png)

The trajectory controller uses physical feedback. Logged actions can convey information about state. Stage comparisons include additional optimization, and paired family intervals do not quantify training seed variability. These goal-image tasks differ from the fixed-target VLA benchmark.
