# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Complete** · 1,170/1,170 paired updates · 10/10 training epochs · 10/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 13:45 UTC+8.

| Epoch 10 Direct | Successes out of 111 |
| --- | --- |
| B | 15 |
| C | 6 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | World loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.11666 | 0.03561 | 0.00000 | 55.0% | 2.89 | 3733 |
| B | 0.12846 | 0.04259 | -0.07253 | 95.0% | 4.13 | 3827 |
| C | 0.11666 | 0.03561 | 0.02330 | 55.0% | 4.02 | 3774 |

Validation at epoch 10 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | raw | 0.05249 | 0.08996 | 0.07858 | 0.0546 | 11.15 | 9.36 |
| A | cal | 0.05012 | 0.08871 | 0.07531 | 0.05182 | 11.15 | 9.4 |
| B | raw | 0.05583 | 0.0794 | 0.07927 | 0.0563 | 11.48 | 8.94 |
| B | cal | 0.05556 | 0.08328 | 0.0797 | 0.05516 | 11.48 | 9.23 |
| C | raw | 0.05249 | 0.08996 | 0.07858 | 0.0546 | 11.15 | 9.36 |
| C | cal | 0.05012 | 0.08871 | 0.07531 | 0.05182 | 11.15 | 9.4 |

![Hybrid A/B/C training and validation](ablation.png)

Final controller shards completed 196/196. Frozen models scored 3/3.

### Final paired controls and physical prediction

| Final metric | B joint | C stop-grad | C minus B [95% CI] |
| --- | --- | --- | --- |
| CEM success | 9/111 | 2/111 | -6.31 [-11.71, -0.90] |
| Direct success | 13/111 | 7/111 | -5.41 [-11.71, +0.90] |
| Direct under lighting shift | 3/111 | 4/111 | +0.90 [-4.50, +8.11] |
| Initial candidate Spearman | 0.245 | 0.410 | +0.17 [+0.10, +0.23] |

Success differences are percentage points. The ranking probe scores 32 fixed plans at the start. CEM replans for up to ten turns. A and C have identical CEM results.

Epoch Direct checks used batches of 16 on one 3090 Ti. Final controls used batches of four on the same 111 cases, keeping every arm on the same GPU per case. The first 32 cases ran on the 3090 Ti and 79 on four 4090s. Direct outcomes changed on two B cases and one C case. Batch shape and device effects were not isolated. Use the final paired controls for comparisons.

| Horizon | Agent (px) | Block (px) | Angle (degrees) | Velocity error |
| --- | --- | --- | --- | --- |
| 1 | +2.06 [+0.06, +4.10] | -0.86 [-2.52, +0.95] | -4.11 [-8.10, -0.49] | +5.93 [+4.73, +7.21] |
| 3 | +1.84 [-1.00, +4.53] | -2.83 [-4.74, -0.92] | -5.17 [-9.75, -1.10] | +5.65 [+4.31, +7.11] |
| 5 | +1.99 [-1.77, +5.57] | -4.50 [-6.93, -2.11] | -7.47 [-12.59, -2.99] | +4.93 [+3.14, +6.71] |
| 10 | +3.18 [-2.93, +8.96] | -13.23 [-17.56, -8.95] | -10.79 [-16.19, -5.44] | +1.89 [-0.44, +4.26] |

The errors are C minus B with equal weight per family. Negative values favor C. Intervals use paired resampling over 37 families, without a multiple-comparison correction. The frozen subset below uses 29 families and a separate readout. TwoRoom position probes use target training data.

[ablation-controllers.json](ablation-controllers.json)

[ablation-offline.json](ablation-offline.json)

[ablation-paired.csv](ablation-paired.csv)

[ablation-frozen.png](ablation-frozen.png)

[ablation-controls.png](ablation-controls.png)

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

**In progress** · 264/1,170 paired updates · 2/10 training epochs · 2/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 15:27 UTC+8.

| Epoch 2 Direct | Successes out of 111 |
| --- | --- |
| Full | 5 |
| RWKV | 5 |
| Hybrid | 4 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.33819 | 0.14165 | 0.01564 | 100.0% | 3.62 | 2911 |
| RWKV | 0.34273 | 0.14279 | 0.01973 | 100.0% | 4.29 | 3905 |
| Hybrid | 0.33844 | 0.14152 | 0.01799 | 100.0% | 4.11 | 3660 |

Validation at epoch 2 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.26674 | 0.21933 | 0.26904 | 0.2663 | 9.45 | 6.65 |
| Full | cal | 0.14859 | 0.15616 | 0.15227 | 0.14671 | 9.45 | 6.84 |
| RWKV | raw | 0.21871 | 0.20158 | 0.22103 | 0.21836 | 8.8 | 7.42 |
| RWKV | cal | 0.13867 | 0.14724 | 0.1421 | 0.13869 | 8.8 | 7.39 |
| Hybrid | raw | 0.11113 | 0.09859 | 0.11303 | 0.11094 | 9.19 | 6.75 |
| Hybrid | cal | 0.13349 | 0.13822 | 0.13721 | 0.13367 | 9.19 | 7.27 |

![Training with a 8-step reset interval training and validation](cap8.png)

### Training with a 16-step reset interval

**Validation in progress** · 351/1,170 paired updates · 3/10 training epochs · 2/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 15:26 UTC+8.

Epoch 3 validation has 0/6 full passes. The paired comparison is released after both BN settings finish for every arm.

| Epoch 2 Direct | Successes out of 111 |
| --- | --- |
| Full | 1 |
| RWKV | 4 |
| Hybrid | 3 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.26058 | 0.11265 | -0.00005 | 100.0% | 6.78 | 2761 |
| RWKV | 0.26098 | 0.10869 | 0.00221 | 100.0% | 8.62 | 3709 |
| Hybrid | 0.26323 | 0.11235 | 0.00197 | 100.0% | 8.1 | 3790 |

Validation at epoch 2 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.12448 | 0.11182 | 0.12705 | 0.12356 | 8.84 | 6.08 |
| Full | cal | 0.13594 | 0.14273 | 0.13942 | 0.13497 | 8.84 | 6.87 |
| RWKV | raw | 0.12919 | 0.12558 | 0.13221 | 0.12891 | 8.24 | 6.94 |
| RWKV | cal | 0.13293 | 0.14021 | 0.13653 | 0.13294 | 8.24 | 7.05 |
| Hybrid | raw | 0.09562 | 0.0829 | 0.09848 | 0.09537 | 8.14 | 6.3 |
| Hybrid | cal | 0.1317 | 0.13659 | 0.13572 | 0.13178 | 8.14 | 6.8 |

![Training with a 16-step reset interval training and validation](cap16.png)

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
