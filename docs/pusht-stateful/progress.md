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

**In progress** · 587/1,170 paired updates · 5/10 training epochs · 5/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 16:57 UTC+8.

| Epoch 5 Direct | Successes out of 111 |
| --- | --- |
| Full | 8 |
| RWKV | 10 |
| Hybrid | 11 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.17117 | 0.07310 | -0.01777 | 100.0% | 3.63 | 2920 |
| RWKV | 0.17181 | 0.07235 | -0.01698 | 100.0% | 4.32 | 3913 |
| Hybrid | 0.16818 | 0.07134 | -0.01770 | 100.0% | 4.15 | 3668 |

Validation at epoch 5 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.06478 | 0.07075 | 0.07628 | 0.0611 | 9.16 | 6.55 |
| Full | cal | 0.07614 | 0.08828 | 0.08873 | 0.07293 | 9.16 | 7.07 |
| RWKV | raw | 0.07818 | 0.08493 | 0.09136 | 0.07559 | 8.79 | 6.84 |
| RWKV | cal | 0.07803 | 0.09234 | 0.09301 | 0.07557 | 8.79 | 7.23 |
| Hybrid | raw | 0.0706 | 0.07742 | 0.08335 | 0.0683 | 9.88 | 7.24 |
| Hybrid | cal | 0.07832 | 0.09185 | 0.09195 | 0.07612 | 9.88 | 7.5 |

![Training with a 8-step reset interval training and validation](cap8.png)

### Training with a 16-step reset interval

**In progress** · 792/1,170 paired updates · 6/10 training epochs · 6/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 16:56 UTC+8.

| Epoch 6 Direct | Successes out of 111 |
| --- | --- |
| Full | 11 |
| RWKV | 9 |
| Hybrid | 10 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.11907 | 0.05658 | -0.03834 | 98.0% | 6.7 | 2773 |
| RWKV | 0.11716 | 0.05485 | -0.03921 | 100.0% | 8.45 | 3747 |
| Hybrid | 0.11803 | 0.05556 | -0.03836 | 100.0% | 8.37 | 3825 |

Validation at epoch 6 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.08914 | 0.10515 | 0.10432 | 0.08886 | 11.0 | 8.19 |
| Full | cal | 0.0707 | 0.08986 | 0.08677 | 0.06996 | 11.0 | 8.1 |
| RWKV | raw | 0.08792 | 0.10599 | 0.10516 | 0.08555 | 10.66 | 8.17 |
| RWKV | cal | 0.07347 | 0.09188 | 0.09136 | 0.07101 | 10.66 | 8.09 |
| Hybrid | raw | 0.07795 | 0.09317 | 0.09503 | 0.076 | 10.21 | 7.78 |
| Hybrid | cal | 0.07251 | 0.09133 | 0.09012 | 0.07026 | 10.21 | 7.87 |

![Training with a 16-step reset interval training and validation](cap16.png)

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
