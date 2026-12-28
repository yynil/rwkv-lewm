# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 702/1,170 paired updates · 6/10 training epochs · 5/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 11:38 UTC+8.

Epoch 6 validation has 4/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 5 Direct | Successes out of 111 |
| --- | --- |
| B | 9 |
| C | 8 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.15374 | 0.05389 | 0.00000 | 100.0% | 2.88 | 3658 |
| B | 0.16544 | 0.05941 | -0.03891 | 98.0% | 4.14 | 3788 |
| C | 0.15374 | 0.05389 | 0.03968 | 100.0% | 4.03 | 3725 |

Validation at epoch 5 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.07946 | 0.09689 | 0.0908 | 0.08017 | 9.18 | 7.13 |
| A | cal | 0.07366 | 0.09538 | 0.08641 | 0.07453 | 9.18 | 7.36 |
| B | raw | 0.06432 | 0.07324 | 0.07678 | 0.06513 | 9.09 | 6.82 |
| B | cal | 0.07343 | 0.08865 | 0.08723 | 0.07366 | 9.09 | 7.18 |
| C | raw | 0.07946 | 0.09689 | 0.0908 | 0.08017 | 9.18 | 7.13 |
| C | cal | 0.07366 | 0.09538 | 0.08641 | 0.07453 | 9.18 | 7.36 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
