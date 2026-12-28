# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 468/1,170 paired updates · 4/10 training epochs · 3/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 10:39 UTC+8.

Epoch 4 validation has 3/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 3 Direct | Successes out of 111 |
| --- | --- |
| B | 2 |
| C | 4 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.20276 | 0.08109 | 0.00000 | 100.0% | 2.88 | 3688 |
| B | 0.21284 | 0.08499 | -0.01773 | 100.0% | 4.12 | 3784 |
| C | 0.20276 | 0.08109 | 0.05332 | 100.0% | 4.01 | 3728 |

Validation at epoch 3 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.09433 | 0.09633 | 0.09808 | 0.09313 | 9.07 | 5.86 |
| A | cal | 0.1036 | 0.11406 | 0.10779 | 0.104 | 9.07 | 6.21 |
| B | raw | 0.09611 | 0.09794 | 0.10157 | 0.09592 | 9.07 | 6.25 |
| B | cal | 0.10242 | 0.1112 | 0.10905 | 0.10297 | 9.07 | 6.67 |
| C | raw | 0.09433 | 0.09633 | 0.09808 | 0.09313 | 9.07 | 5.86 |
| C | cal | 0.1036 | 0.11406 | 0.10779 | 0.104 | 9.07 | 6.21 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
