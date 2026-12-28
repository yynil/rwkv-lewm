# PushT · Full causal multi-head attention

[Protocol](../../experiments/smol_full/README.md) · [Aggregates](summary.json) · [Hybrid](../pusht-smol-d/README.md)

## Simulator success

Primary endpoint: clean SFT success over 100 fixed starts per seed. [SmolVLA with vision adaptation](https://arxiv.org/html/2612.05650v1#S4.SS3) reports 68 ± 5% at 20k steps. Our simulator pretraining and action horizons differ. PPO adds online training. Means and sample SD require all four seeds. Dashes indicate pending tests.

| Stage | Condition | 1000 | 2000 | 3000 | 4000 | Mean ± SD (%) |
|---|---|---:|---:|---:|---:|---:|
| SFT | clean | — | — | — | — | — |
| SFT | dark | — | — | — | — | — |
| SFT | shadow | — | — | — | — | — |
| SFT | noise | — | — | — | — | — |
| PPO | clean | — | — | — | — | — |
| PPO | dark | — | — | — | — | — |
| PPO | shadow | — | — | — | — | — |
| PPO | noise | — | — | — | — | — |

## Training

Metrics use up to ten recent committed updates at the current sequence length.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 38 | 1 | 64 | 0.61781 | 0.17299 | 0.44005 | 100% | 166.79 | 8377 | 0 | 0 |
| 2000 | 38 | 1 | 64 | 0.57100 | 0.15765 | 0.44914 | 100% | 166.55 | 8377 | 0 | 0 |
| 3000 | 38 | 1 | 64 | 0.54940 | 0.13607 | 0.44933 | 100% | 164.35 | 8377 | 0 | 0 |
| 4000 | 38 | 1 | 64 | 0.66877 | 0.19769 | 0.39656 | 100% | 164.98 | 8377 | 0 | 0 |

![Training and validation curves](curves.png)

Validation uses all 111 held-out trajectories of 512 transitions. Dashed curves use raw BN. Solid curves use BN recalibrated on training data. Values below one beat the corresponding baseline.
