# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 351/1,170 paired updates · 3/10 training epochs · 2/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 10:09 UTC+8.

Epoch 3 validation has 2/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 2 Direct | Successes out of 111 |
| --- | --- |
| B | 1 |
| C | 2 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.24766 | 0.10637 | 0.00000 | 100.0% | 2.94 | 3692 |
| B | 0.26094 | 0.11230 | -0.00245 | 100.0% | 4.32 | 3782 |
| C | 0.24766 | 0.10637 | 0.06155 | 100.0% | 4.24 | 3732 |

Validation at epoch 2 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.15155 | 0.14168 | 0.15302 | 0.15056 | 10.13 | 6.95 |
| A | cal | 0.13671 | 0.15023 | 0.13837 | 0.13671 | 10.13 | 7.32 |
| B | raw | 0.2078 | 0.20256 | 0.21108 | 0.20773 | 9.48 | 7.55 |
| B | cal | 0.13858 | 0.15043 | 0.14244 | 0.13869 | 9.48 | 7.48 |
| C | raw | 0.15155 | 0.14168 | 0.15302 | 0.15056 | 10.13 | 6.95 |
| C | cal | 0.13671 | 0.15023 | 0.13837 | 0.13671 | 10.13 | 7.32 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
