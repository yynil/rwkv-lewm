# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Validation in progress** · 936/1,170 paired updates · 8/10 training epochs · 7/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 12:37 UTC+8.

Epoch 8 validation has 4/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 7 Direct | Successes out of 111 |
| --- | --- |
| B | 16 |
| C | 8 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.13099 | 0.04273 | 0.00000 | 91.0% | 2.88 | 3687 |
| B | 0.14148 | 0.04835 | -0.05689 | 99.0% | 4.13 | 3778 |
| C | 0.13099 | 0.04273 | 0.03029 | 91.0% | 4.01 | 3727 |

Validation at epoch 7 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.06083 | 0.08232 | 0.0783 | 0.06217 | 9.52 | 7.97 |
| A | cal | 0.0614 | 0.0875 | 0.07952 | 0.06176 | 9.52 | 8.33 |
| B | raw | 0.08234 | 0.10334 | 0.10245 | 0.08381 | 11.48 | 8.59 |
| B | cal | 0.06853 | 0.09107 | 0.08827 | 0.06822 | 11.48 | 8.62 |
| C | raw | 0.06083 | 0.08232 | 0.0783 | 0.06217 | 9.52 | 7.97 |
| C | cal | 0.0614 | 0.0875 | 0.07952 | 0.06176 | 9.52 | 8.33 |

![Hybrid A/B/C training and validation](ablation.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
