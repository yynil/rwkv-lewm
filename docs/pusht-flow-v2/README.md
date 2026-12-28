# Standard PushT · Hybrid 3∶1 · V2

[Protocol and reproduction](../../experiments/pusht_rl/README.md) · [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4)

V2 uses luminance and the largest connected component. Only seed 1000 overlaps with V1.

The published vision-adapted SmolVLA mean is 68% on this task. This run uses a pretrained dynamics model, a task-specific RGB pose estimate and additional simulator interactions for PPO. Training costs differ. Each test uses 100 starts, seeds 1000–1099, and at most 300 actions per start. A dash denotes an unfinished evaluation.

| Seed | SFT steps | SFT hits | PPO updates | RL interactions | PPO hits | SFT / PPO mean peak coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1000 | 20000 | 14 | 96 | 869312 | 10 | 0.778 / 0.768 |
| 2000 | 20000 | 20 | 96 | 871193 | 16 | 0.752 / 0.791 |
| 3000 | 20000 | 15 | 46 | 418999 | — | 0.783 / — |

![Learning curves and fixed test outcomes](curves.png)
