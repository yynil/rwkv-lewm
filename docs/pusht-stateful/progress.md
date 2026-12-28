# PushT experiment progress

[Completed studies](README.md) · [Source and protocol](../../experiments/README.md)

## INTACT gradient ablation

Eight-layer Hybrid 3∶1, SADL 0.01, full BPTT. A trains only the world model. B trains jointly. C restricts action gradients to the private actor and context mapping. A and C must have identical world weights and buffers at every step. World and actor gradients are clipped separately. Only B and C run Direct control.

### Hybrid A/B/C

**Training complete, evaluation in progress** · 1,170/1,170 paired updates · 10/10 training epochs · 10/10 epochs with all six validation passes. Checkpoint recorded 2026-12-28 13:45 UTC+8.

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

Final controller shards completed 0/196. Frozen models scored 0/3.

## Length extrapolation

Each length pairs Full, RWKV and Hybrid. The whole-episode reference completed 1,170 steps. Short-context jobs wait for the full ablation and frozen diagnostics. [Simulator coverage](paths.png) uses 111 continuous paths of 256 model steps each.

### Training with a 8-step reset interval

Awaiting formal training. No acceptance batches counted.

### Training with a 16-step reset interval

Awaiting formal training. No acceptance batches counted.

All runs use one training seed. The validation table includes only paired epochs. Timing is measured per arm and excludes downstream evaluation.
