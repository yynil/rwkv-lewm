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
| 1000 | 126 | 3 | 64 | 0.33604 | 0.04633 | 0.70274 | 100% | 167.05 | 8384 | 0 | 0 |
| 2000 | 127 | 3 | 64 | 0.25789 | 0.04170 | 0.63385 | 100% | 166.11 | 8384 | 0 | 0 |
| 3000 | 128 | 3 | 64 | 0.26615 | 0.03734 | 0.62451 | 100% | 164.59 | 8384 | 0 | 0 |
| 4000 | 128 | 3 | 64 | 0.34004 | 0.05305 | 0.68121 | 100% | 164.46 | 8384 | 0 | 0 |

![Training and validation curves](curves.png)

Validation uses all 111 held-out trajectories of 512 transitions. Dashed curves use raw BN. Solid curves use BN recalibrated on training data. Values below one beat the corresponding baseline.

| Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 2 | raw | 0.07993 | 0.01846 | 0.08010 | 0.69971 | 0.85858 | 5.55733 | 5.09689 |
| 1000 | 2 | cal | 0.06624 | 0.01764 | 0.06641 | 0.74696 | 0.82552 | 5.55733 | 5.09941 |
| 2000 | 2 | raw | 0.05172 | 0.02277 | 0.05479 | 0.88753 | 0.99468 | 6.70879 | 5.66161 |
| 2000 | 2 | cal | 0.05094 | 0.02323 | 0.05415 | 0.94074 | 1.02417 | 6.70879 | 5.58454 |
| 3000 | 2 | raw | 0.04403 | 0.01720 | 0.04673 | 0.81438 | 0.97577 | 6.73082 | 5.56020 |
| 3000 | 2 | cal | 0.04373 | 0.01759 | 0.04644 | 0.93511 | 1.00799 | 6.73082 | 5.53381 |
| 4000 | 2 | raw | 0.11991 | 0.02354 | 0.12000 | 0.65900 | 0.74301 | 7.74249 | 6.42763 |
| 4000 | 2 | cal | 0.10448 | 0.02283 | 0.10457 | 0.62796 | 0.72499 | 7.74249 | 6.49543 |
