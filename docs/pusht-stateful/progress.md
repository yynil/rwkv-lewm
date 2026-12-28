# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**In progress** · 1,053/1,170 paired updates · 9/10 training epochs · 9/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 13:15 UTC+8.

| Epoch 9 Direct | Successes out of 111 |
| --- | --- |
| B | 16 |
| C | 11 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.12324 | 0.03907 | 0.00000 | 83.0% | 2.9 | 3651 |
| B | 0.13339 | 0.04486 | -0.06503 | 99.0% | 4.17 | 3812 |
| C | 0.12324 | 0.03907 | 0.02686 | 83.0% | 4.05 | 3746 |

Validation at epoch 9 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.06358 | 0.09482 | 0.08787 | 0.06615 | 11.88 | 9.04 |
| A | cal | 0.06026 | 0.09553 | 0.08331 | 0.06049 | 11.88 | 9.24 |
| B | raw | 0.05494 | 0.07878 | 0.0786 | 0.05434 | 10.95 | 8.74 |
| B | cal | 0.05691 | 0.08466 | 0.08071 | 0.0556 | 10.95 | 8.91 |
| C | raw | 0.06358 | 0.09482 | 0.08787 | 0.06615 | 11.88 | 9.04 |
| C | cal | 0.06026 | 0.09553 | 0.08331 | 0.06049 | 11.88 | 9.24 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
