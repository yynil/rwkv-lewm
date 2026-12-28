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
| 1000 | 6 | 1 | 64 | 0.84361 | 0.23271 | 0.19188 | 100% | 167.96 | 8377 | 0 | 0 |
| 2000 | 6 | 1 | 64 | 0.85091 | 0.23883 | 0.18877 | 100% | 166.72 | 8377 | 0 | 0 |
| 3000 | 6 | 1 | 64 | 0.84252 | 0.23267 | 0.19267 | 100% | 165.02 | 8377 | 0 | 0 |
| 4000 | 6 | 1 | 64 | 0.84708 | 0.23710 | 0.19285 | 100% | 165.29 | 8377 | 0 | 0 |

![Training and validation curves](curves.png)

Validation uses all 111 held-out trajectories of 512 transitions. Dashed curves use raw BN. Solid curves use BN recalibrated on training data. Values below one beat the corresponding baseline.
