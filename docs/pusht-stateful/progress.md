# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**In progress** · 117/1,170 paired updates · 1/10 training epochs · 1/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 09:15 UTC+8.

| Epoch 1 Direct | Successes out of 111 |
| --- | --- |
| B | 1 |
| C | 0 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.53490 | 0.19680 | 0.00000 | 100.0% | 2.92 | 3672 |
| B | 0.53560 | 0.19716 | 0.06813 | 100.0% | 4.25 | 3758 |
| C | 0.53490 | 0.19680 | 0.07554 | 100.0% | 4.11 | 3712 |

Validation at epoch 1 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 1.89568 | 0.22666 | 1.89566 | 1.89532 | 8.38 | 7.92 |
| A | cal | 0.18433 | 0.20719 | 0.18439 | 0.18439 | 8.38 | 8.62 |
| B | raw | 1.0375 | 0.33245 | 1.03764 | 1.03741 | 7.34 | 7.78 |
| B | cal | 0.1829 | 0.20545 | 0.18372 | 0.1829 | 7.34 | 8.32 |
| C | raw | 1.89568 | 0.22666 | 1.89566 | 1.89532 | 8.38 | 7.92 |
| C | cal | 0.18433 | 0.20719 | 0.18439 | 0.18439 | 8.38 | 8.62 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
