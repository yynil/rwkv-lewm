# Standard PushT · Hybrid 3∶1 · V1

[Protocol and reproduction](../../experiments/pusht_rl/README.md) · [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4)

V1 ends after seed 1000. The [V2 schedule](../../experiments/pusht_rl/README.md) keeps all four seeds.

The published vision-adapted SmolVLA mean is 68% on this task. This run uses a pretrained dynamics model, a task-specific RGB pose estimate and additional simulator interactions for PPO. Training costs differ. Each test uses 100 starts, seeds 1000–1099, and at most 300 actions per start. A dash denotes an unfinished evaluation.

| Seed | SFT steps | SFT hits | PPO updates | RL interactions | PPO hits | SFT / PPO mean peak coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1000 | 20000 | 7 | 96 | 869367 | 20 | 0.688 / 0.775 |

![Learning curves and fixed test outcomes](curves.png)
