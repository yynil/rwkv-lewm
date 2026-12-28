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
| 1000 | 66 | 2 | 64 | 0.56450 | 0.14975 | 0.50088 | 100% | 167.31 | 8384 | 0 | 0 |
| 2000 | 67 | 2 | 64 | 0.41300 | 0.08725 | 0.55175 | 100% | 167.05 | 8384 | 0 | 0 |
| 3000 | 67 | 2 | 64 | 0.39172 | 0.06053 | 0.58044 | 100% | 163.94 | 8384 | 0 | 0 |
| 4000 | 67 | 2 | 64 | 0.53914 | 0.13761 | 0.52276 | 100% | 164.82 | 8384 | 0 | 0 |

![Training and validation curves](curves.png)

Validation uses all 111 held-out trajectories of 512 transitions. Dashed curves use raw BN. Solid curves use BN recalibrated on training data. Values below one beat the corresponding baseline.

| Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 1 | raw | 0.18032 | 0.02626 | 0.18033 | 0.47979 | 0.57881 | 9.68134 | 7.60164 |
| 1000 | 1 | cal | 0.16695 | 0.02740 | 0.16697 | 0.50049 | 0.59416 | 9.68134 | 7.89572 |
| 2000 | 1 | raw | 0.15255 | 0.02791 | 0.15260 | 0.51896 | 0.70768 | 9.42931 | 7.48355 |
| 2000 | 1 | cal | 0.12683 | 0.02736 | 0.12688 | 0.51320 | 0.67946 | 9.42931 | 7.66586 |
| 3000 | 1 | raw | 0.13211 | 0.02032 | 0.13213 | 0.61013 | 0.75552 | 6.89949 | 5.91126 |
| 3000 | 1 | cal | 0.10275 | 0.01903 | 0.10277 | 0.57256 | 0.68921 | 6.89949 | 6.17625 |
| 4000 | 1 | raw | 0.19898 | 0.03145 | 0.19901 | 0.50017 | 0.63196 | 10.86687 | 8.36919 |
| 4000 | 1 | cal | 0.16109 | 0.02986 | 0.16112 | 0.47092 | 0.58227 | 10.86687 | 8.88053 |
