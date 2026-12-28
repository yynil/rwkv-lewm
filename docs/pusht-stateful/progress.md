# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 819/1,170 paired updates · 7/10 training epochs · 6/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 12:08 UTC+8.

Epoch 7 validation has 4/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 6 Direct | Successes out of 111 |
| --- | --- |
| B | 11 |
| C | 7 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.14018 | 0.04740 | 0.00000 | 93.0% | 2.89 | 3661 |
| B | 0.15081 | 0.05258 | -0.04862 | 100.0% | 4.13 | 3789 |
| C | 0.14018 | 0.04740 | 0.03473 | 93.0% | 4.02 | 3727 |

Validation at epoch 6 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.08482 | 0.1121 | 0.10157 | 0.08614 | 10.24 | 8.15 |
| A | cal | 0.06919 | 0.09588 | 0.08552 | 0.07048 | 10.24 | 8.08 |
| B | raw | 0.07315 | 0.08986 | 0.08897 | 0.07405 | 10.6 | 8.13 |
| B | cal | 0.06858 | 0.08765 | 0.08491 | 0.06906 | 10.6 | 8.11 |
| C | raw | 0.08482 | 0.1121 | 0.10157 | 0.08614 | 10.24 | 8.15 |
| C | cal | 0.06919 | 0.09588 | 0.08552 | 0.07048 | 10.24 | 8.08 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
