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

**In progress** · 157/1,170 paired updates · 1/10 training epochs · 1/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 14:58 UTC+8.

| Epoch 1 Direct | Successes out of 111 |
| --- | --- |
| Full | 2 |
| RWKV | 0 |
| Hybrid | 2 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.51636 | 0.18412 | 0.05163 | 100.0% | 3.65 | 2924 |
| RWKV | 0.52883 | 0.18446 | 0.05722 | 100.0% | 4.35 | 3927 |
| Hybrid | 0.52656 | 0.18848 | 0.05551 | 100.0% | 4.17 | 3677 |

Validation at epoch 1 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 1.79724 | 0.35825 | 1.7973 | 1.79664 | 8.17 | 7.89 |
| Full | cal | 0.19034 | 0.21202 | 0.19127 | 0.18852 | 8.17 | 9.21 |
| RWKV | raw | 2.4652 | 0.42781 | 2.46538 | 2.46518 | 6.84 | 7.34 |
| RWKV | cal | 0.18196 | 0.20127 | 0.18293 | 0.18196 | 6.84 | 9.04 |
| Hybrid | raw | 1.91573 | 0.24851 | 1.91584 | 1.91575 | 8.26 | 6.57 |
| Hybrid | cal | 0.19165 | 0.21358 | 0.19258 | 0.19164 | 8.26 | 8.97 |

![Training with a 8-step reset interval training and validation](cap8.png)

### Training with a 16-step reset interval

**In progress** · 207/1,170 paired updates · 1/10 training epochs · 1/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 14:58 UTC+8.

| Epoch 1 Direct | Successes out of 111 |
| --- | --- |
| Full | 2 |
| RWKV | 1 |
| Hybrid | 2 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.41281 | 0.16123 | 0.02662 | 100.0% | 6.9 | 2734 |
| RWKV | 0.42611 | 0.16327 | 0.03264 | 100.0% | 8.91 | 3695 |
| Hybrid | 0.41880 | 0.16104 | 0.03051 | 100.0% | 8.22 | 3770 |

Validation at epoch 1 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.98414 | 0.20016 | 0.98442 | 0.98369 | 7.81 | 6.6 |
| Full | cal | 0.18952 | 0.20896 | 0.19042 | 0.18819 | 7.81 | 8.76 |
| RWKV | raw | 1.19105 | 0.26102 | 1.19128 | 1.19102 | 6.72 | 6.27 |
| RWKV | cal | 0.1863 | 0.20598 | 0.18715 | 0.18629 | 6.72 | 8.13 |
| Hybrid | raw | 0.92114 | 0.33101 | 0.92144 | 0.92101 | 6.66 | 7.04 |
| Hybrid | cal | 0.17806 | 0.19534 | 0.17884 | 0.17807 | 6.66 | 7.92 |

![Training with a 16-step reset interval training and validation](cap16.png)

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
