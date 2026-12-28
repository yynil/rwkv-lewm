# PushT · Hybrid 3∶1 · V3

[Protocol and code](../../experiments/pusht_rl_v3/README.md) · [Numerical results](summary.json) · [V2](../pusht-flow-v2/README.md)

Queue status **paused during PPO**. CPU checks passed. CUDA acceptance passed.
Completed **24/24 SFT** and **0/8 direct PPO** runs with 1,505,736 checkpointed training actions from PPO.

Select the top two arms using 100 separate screening starts per seed after all SFT evaluations. The fixed 100 test starts and the 32 monitoring starts never enter selection.
Selected arms are C, E.

Success requires overlap above 95% within 300 actions. Values below show the mean and sample SD in percentage points across four training seeds. A dash marks missing or incomplete results. The 68% [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4) comes from a different training budget. We share a pretrained backbone and use RGB-derived geometry.

| Arm | Trainable in SFT | Screen | SFT test | PPO test | PPO − SFT (pp) |
|---|---:|---:|---:|---:|---:|
| A | 1,277,056 | 14.75 ± 3.59 | 17.25 ± 3.20 | — | — |
| B | 1,440,179 | 12.25 ± 2.99 | 11.00 ± 3.74 | — | — |
| C | 8,242,483 | 19.25 ± 5.38 | 15.50 ± 3.79 | — | — |
| D | 25,973,491 | 14.50 ± 1.91 | 10.50 ± 4.04 | — | — |
| E | 9,328,563 | 18.00 ± 2.16 | 9.75 ± 1.26 | — | — |
| F | 27,059,571 | 13.75 ± 5.56 | 11.25 ± 2.50 | — | — |

![Learning curves and closed-loop success](curves.png)

| Arm | Seed | SFT step | Screen /100 | SFT /100 | PPO update | PPO actions | PPO /100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1000 | 20000 | 12 | 14 | — | — | — |
| A | 2000 | 20000 | 13 | 20 | — | — | — |
| A | 3000 | 20000 | 20 | 15 | — | — | — |
| A | 4000 | 20000 | 14 | 20 | — | — | — |
| B | 1000 | 20000 | 9 | 6 | — | — | — |
| B | 2000 | 20000 | 13 | 12 | — | — | — |
| B | 3000 | 20000 | 11 | 11 | — | — | — |
| B | 4000 | 20000 | 16 | 15 | — | — | — |
| C | 1000 | 20000 | 18 | 10 | 56 | 526724 | — |
| C | 2000 | 20000 | 26 | 18 | 52 | 489655 | — |
| C | 3000 | 20000 | 20 | 18 | — | — | — |
| C | 4000 | 20000 | 13 | 16 | — | — | — |
| D | 1000 | 20000 | 15 | 16 | — | — | — |
| D | 2000 | 20000 | 13 | 8 | — | — | — |
| D | 3000 | 20000 | 13 | 11 | — | — | — |
| D | 4000 | 20000 | 17 | 7 | — | — | — |
| E | 1000 | 20000 | 17 | 8 | 52 | 489357 | — |
| E | 2000 | 20000 | 16 | 10 | — | — | — |
| E | 3000 | 20000 | 21 | 11 | — | — | — |
| E | 4000 | 20000 | 18 | 10 | — | — | — |
| F | 1000 | 20000 | 11 | 14 | — | — | — |
| F | 2000 | 20000 | 22 | 11 | — | — | — |
| F | 3000 | 20000 | 12 | 12 | — | — | — |
| F | 4000 | 20000 | 10 | 8 | — | — | — |

Paired differences, gains and losses on matched starts are in the numerical results. The same starts recur across seeds.
