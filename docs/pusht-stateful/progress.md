# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 1,053/1,170 paired updates · 9/10 training epochs · 8/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 13:07 UTC+8.

Epoch 9 validation has 0/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 8 Direct | Successes out of 111 |
| --- | --- |
| B | 17 |
| C | 9 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.12324 | 0.03907 | 0.00000 | 83.0% | 2.9 | 3651 |
| B | 0.13339 | 0.04486 | -0.06503 | 99.0% | 4.17 | 3812 |
| C | 0.12324 | 0.03907 | 0.02686 | 83.0% | 4.05 | 3746 |

Validation at epoch 8 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.06167 | 0.08733 | 0.08103 | 0.06206 | 9.59 | 8.33 |
| A | cal | 0.05732 | 0.08974 | 0.07905 | 0.05878 | 9.59 | 8.53 |
| B | raw | 0.06925 | 0.09409 | 0.09041 | 0.07003 | 11.45 | 8.66 |
| B | cal | 0.06363 | 0.08865 | 0.08493 | 0.06321 | 11.45 | 8.82 |
| C | raw | 0.06167 | 0.08733 | 0.08103 | 0.06206 | 9.59 | 8.33 |
| C | cal | 0.05732 | 0.08974 | 0.07905 | 0.05878 | 9.59 | 8.53 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
