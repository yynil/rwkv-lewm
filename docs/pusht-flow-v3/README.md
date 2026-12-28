# PushT · Hybrid 3∶1 · V3

[Protocol and code](../../experiments/pusht_rl_v3/README.md) · [Numerical results](summary.json) · [V2](../pusht-flow-v2/README.md)

Queue status **sft**. CPU checks passed. CUDA acceptance passed.
Completed **2/24 SFT** and **0/8 direct PPO** runs with 0 checkpointed training actions from PPO.

Select the top two arms using 100 separate screening starts per seed after all SFT evaluations. The fixed 100 test starts and the 32 monitoring starts never enter selection.
Selected arms are pending.

Success requires overlap above 95% within 300 actions. Values below show the mean and sample SD in percentage points across four training seeds. A dash marks missing or incomplete results. The 68% [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4) comes from a different training budget. We share a pretrained backbone and use RGB-derived geometry.

| Arm | Trainable in SFT | Screen | SFT test | PPO test | PPO − SFT (pp) |
|---|---:|---:|---:|---:|---:|
| A | 1,277,056 | — | — | — | — |
| B | 1,440,179 | — | — | — | — |
| C | 8,242,483 | — | — | — | — |
| D | 25,973,491 | — | — | — | — |
| E | 9,328,563 | — | — | — | — |
| F | 27,059,571 | — | — | — | — |

![Learning curves and closed-loop success](curves.png)

| Arm | Seed | SFT step | Screen /100 | SFT /100 | PPO update | PPO actions | PPO /100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1000 | 20000 | 12 | 14 | — | — | — |
| B | 1000 | 20000 | 9 | 6 | — | — | — |
| C | 1000 | 20000 | — | — | — | — | — |
| D | 1000 | 500 | — | — | — | — | — |

Paired differences, gains and losses on matched starts are in the numerical results. The same starts recur across seeds.
