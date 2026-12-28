# PushT · Full Attention, RWKV-v7 and Hybrid 3:1

[Training and evaluation protocol](../../experiments/curriculum/README.md) · single seed 3072

The simulator bank contains 1536 continuous training trajectories of 256 steps and 111 held-out trajectories of 512 steps. The splits use disjoint start families. The CPU checks passed for gradient continuity, rollout replay, complete data coverage, simulator resets and report generation. Each world transition represents five primitive actions.

**12 / 264 paired optimizer updates** · epoch 1/10 · 64 steps per window

Means over the latest 10 updates in this stage. Timing is per model. Memory is the maximum allocated during this interval.

| Model | Loss | One-step MSE | AR16 | AR64 | Grad > 1 | Seconds | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 1.01391 | 0.22716 | 0.19563 | 0.18635 | 100.0% | 59.39 | 2597 |
| RWKV | 1.00807 | 0.22438 | 0.19470 | 0.18562 | 100.0% | 93.89 | 2591 |
| Hybrid | 0.99704 | 0.22340 | 0.19806 | 0.19024 | 100.0% | 85.99 | 2591 |

![Training curves](training.png)

The trajectory controller uses physical feedback. Logged actions can convey information about state. Stage comparisons include additional optimization, and paired family intervals do not quantify training seed variability. These goal-image tasks differ from the fixed-target VLA benchmark.
