# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 585/1,170 paired updates · 5/10 training epochs · 4/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 11:08 UTC+8.

Epoch 5 validation has 3/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 4 Direct | Successes out of 111 |
| --- | --- |
| B | 7 |
| C | 6 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.17311 | 0.06445 | 0.00000 | 99.0% | 2.89 | 3668 |
| B | 0.18482 | 0.06907 | -0.02907 | 100.0% | 4.12 | 3805 |
| C | 0.17311 | 0.06445 | 0.04622 | 99.0% | 4.02 | 3741 |

Validation at epoch 4 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.08105 | 0.08777 | 0.08795 | 0.08136 | 9.13 | 6.7 |
| A | cal | 0.08644 | 0.10192 | 0.09471 | 0.08698 | 9.13 | 6.89 |
| B | raw | 0.08028 | 0.08784 | 0.0899 | 0.08122 | 9.08 | 6.52 |
| B | cal | 0.0841 | 0.09642 | 0.09404 | 0.08466 | 9.08 | 6.73 |
| C | raw | 0.08105 | 0.08777 | 0.08795 | 0.08136 | 9.13 | 6.7 |
| C | cal | 0.08644 | 0.10192 | 0.09471 | 0.08698 | 9.13 | 6.89 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
