# Goal-free Hybrid prediction

The [128-step SO-100 continuation](LONG128.md) documents the longer action-prefix head, asynchronous grid loading, full BPTT checks and matched four-GPU batch measurements.

The experimental branch adds an action-prefix predictor to the [frozen-vision Hybrid](../smol_hybrid) world model. It draws on [Fast-JEPA](https://arxiv.org/html/2611.25927v1#S3.SS3). It omits the goal-conditioned action generator, INTACT supervision and planning. The predictor has no goal input. Task-specific supervision is deferred to the frozen-world policy stage.

## Integration

1. Apply `prefix_jepa.attach(model)` after shared initialization, before constructing the optimizer. Rebuild the optimizer if the previous factory already created it. Use 18 input coordinates for the robot arm and 10 for PushT. The two tasks share the spatial adapter, projector, Hybrid dynamics, recursive output projector and prefix head. Reset BN statistics and reinitialize the action encoder and optimizer on transfer. Remove the rendered target from PushT observations before feature extraction. Keep trajectory identities, actions and splits unchanged.
2. Use a batch-first sequence of Z with shape [B,T+1,192], standardized controls U with shape [B,T,A] and causal Hybrid outputs Y with shape [B,T,192]. Before the teacher projection, Y at index t has already consumed action t. A query at t can use only Y at t−1 or zeros for the initial observation. Each prediction is anchored to a real observation, with shared action encoder parameters and two causal attention layers over the action prefixes.
3. Retain one-step teacher MSE, SIGReg at 0.015, SADL at 0.01 once, and the sum of the 4, 8, 16, 32 and 64 step recursive MSEs times 0.05. Add `prefix_jepa.loss(model, Z, U, Y, start, stats)` once. It includes a weight of 0.25 on the mean of 96 prediction errors, covering all 64 horizons at the segment start and 32 more at the midpoint. Both branches retain future target gradients. Full BPTT and the existing global BN statistics are preserved. The causality checks apply at fixed latent and history inputs. Training BN still pools observations across time and batch.
4. For a single candidate, `query(model, current, previous, actions, last_only=True)` returns the last prediction. Use fixed BN statistics during evaluation. Shuffle only the future actions when evaluating sensitivity at a given history. Compare each horizon against persistence from the same anchor.

Run the CPU tests from the repository root with the existing LeWM environment.

```sh
PYTHONPATH=src python experiments/goal_free/test_prefix.py
```

## Engineering checks

The comparison used 128 real 64-step windows in one global update, split into four shards of 32. With dropout disabled, single-device and distributed total losses differed by 1.79e-7, direct MSE by 2.98e-8 and one-step MSE by 2.98e-8. Gradient cosine was 1.0. Across 399 disposable validation windows, aggregate prediction errors matched and the largest difference in representation statistics was 2.38e-7. With dropout enabled, replay after an atomic checkpoint reproduced the next gradients, weights and random streams exactly. Both action interfaces passed prefix and gradient checks. The transfer pipeline passed disposable 64, 128 and 256 step updates and strict state loading into the policy wrapper.

These tests measure numerical consistency. The [SO-100 SADL comparison](SADL.md) tracks training and validation separately. The [paired PushT protocol](PUSHT_SFT.md) follows each verified parent through adaptation, policy SFT and closed-loop evaluation. Control conclusions are deferred until all three policies have been evaluated. This directory contains the prediction head, aggregate metric utilities and tests. Dataset caches, weights and host orchestration are excluded.
