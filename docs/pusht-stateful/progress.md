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

**In progress** · 986/1,170 paired updates · 8/10 training epochs · 8/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 18:41 UTC+8.

| Epoch 8 Direct | Successes out of 111 |
| --- | --- |
| Full | 15 |
| RWKV | 20 |
| Hybrid | 19 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.09755 | 0.04964 | -0.04424 | 100.0% | 3.62 | 2924 |
| RWKV | 0.09317 | 0.04704 | -0.04587 | 99.0% | 4.32 | 3934 |
| Hybrid | 0.09228 | 0.04748 | -0.04578 | 100.0% | 4.14 | 3685 |

Validation at epoch 8 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.07099 | 0.08977 | 0.08901 | 0.06784 | 11.89 | 8.76 |
| Full | cal | 0.06329 | 0.08461 | 0.08289 | 0.06016 | 11.89 | 8.87 |
| RWKV | raw | 0.07518 | 0.09806 | 0.09761 | 0.07117 | 11.61 | 8.62 |
| RWKV | cal | 0.06689 | 0.09166 | 0.09088 | 0.06301 | 11.61 | 8.76 |
| Hybrid | raw | 0.07132 | 0.0932 | 0.09198 | 0.06794 | 11.92 | 9.17 |
| Hybrid | cal | 0.06541 | 0.08933 | 0.08735 | 0.0623 | 11.92 | 9.16 |

![Training with a 8-step reset interval training and validation](cap8.png)

### Training with a 16-step reset interval

**Complete** · 1,170/1,170 paired updates · 10/10 training epochs · 10/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 18:14 UTC+8.

| Epoch 10 Direct | Successes out of 111 |
| --- | --- |
| Full | 18 |
| RWKV | 12 |
| Hybrid | 22 |

Last 100 committed updates. The clip column measures the fraction of pre-clip norms above 1.

| Arm | Total loss | Prediction MSE | Action loss | Clip | Seconds/batch | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 0.06890 | 0.04379 | -0.06086 | 96.0% | 6.67 | 2762 |
| RWKV | 0.06436 | 0.04240 | -0.06458 | 99.0% | 8.43 | 3761 |
| Hybrid | 0.06632 | 0.04314 | -0.06229 | 96.0% | 8.37 | 3832 |

Validation at epoch 10 on 396,021 windows. Raw and calibrated BN use identical weights. Calibration uses 8,192 train-only windows.

| Arm | BN | Carry MSE | Persistence | Wrong action | Sliding MSE | H rank | Z rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full | raw | 0.05842 | 0.07594 | 0.07886 | 0.05804 | 12.09 | 8.96 |
| Full | cal | 0.05503 | 0.08052 | 0.07721 | 0.05458 | 12.09 | 9.18 |
| RWKV | raw | 0.06231 | 0.0869 | 0.08585 | 0.05966 | 11.49 | 8.99 |
| RWKV | cal | 0.05714 | 0.08524 | 0.08182 | 0.05502 | 11.49 | 9.17 |
| Hybrid | raw | 0.05571 | 0.07872 | 0.07832 | 0.05414 | 11.48 | 9.09 |
| Hybrid | cal | 0.05496 | 0.08366 | 0.07951 | 0.05298 | 11.48 | 9.26 |

![Training with a 16-step reset interval training and validation](cap16.png)

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
