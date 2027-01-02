# PushT joint adaptation with parallel action regression

[Progress and curves](PROGRESS.md) · [Vision and flow-expert reference](../vision_full/PROGRESS.md)

The experiment tests how much control a small one-pass action head can recover when vision and dynamics adapt together. The original SmolVLA visual front end, the SO-100 pretrained Hybrid and its calibrated PushT adaptation initialize every fit. No E/F task-tuned features, action-expert labels, reward, critic, online RL, CEM or INTACT enter these updates.

| Arm | Head | Head parameters | Adaptation of vision, connector and world model |
|---|---|---:|---|
| J1 | MLP | 2,548,996 | Rank-8 LoRA on linear layers, alpha 16 |
| J2 | MLP | 2,548,996 | All active parameters |
| J3 | Parallel Transformer | 2,472,194 | Rank-8 LoRA on linear layers, alpha 16 |
| J4 | Parallel Transformer | 2,472,194 | All active parameters |

The heads use the same 64 spatial tokens, H, Z, the preceding Hybrid output, and current pusher position. Each predicts 50 future target positions as offsets from the current position in 100-pixel units. Smooth L1 uses beta 0.1 and excludes padded positions. The Transformer predicts all positions in parallel with learned queries. The head consumes spatial tokens directly, so high closed-loop success alone cannot establish dependence on memory.

## Training

Each arm uses two seeds, 1000 and 2000. The 206 training demonstrations supply 25,650 frames. Each seed follows the original shuffled stream of 40,000 batches of 32. All four arms use full BPTT on the observed prefix of the current five-command phase, live image recomputation, and unchanged BN running statistics. Only valid transitions ending at or before the query contribute to the world objective. The future action labels appear solely in the supervised loss.

The joint objective adds one-step JEPA, 0.25 times direct action-prefix MSE, 0.05 times mean recursive MSE at 10, 20, 40 and 50 simulator steps, 0.015 times SIGReg and 0.01 times the raw SADL penalty. The original regularizer processes all 32 current samples together with an independent per-seed projection stream. The future target retains gradients. Auxiliary predictors receive the same adaptation type as the dynamics.

AdamW uses betas 0.9 and 0.95, epsilon 1e-8, weight decay 1e-10, global clipping at 10, and FP32 master parameters. Peak rates are 0.0003 for the action head and 0.00002 for the backbone. The 1,000-step warmup leads into cosine decay. At step 20,001 a 500-step ramp begins to one fifth of peak, preserving AdamW moments. Native BF16 layers keep their forward precision. A common schedule tests this operating point. It does not estimate the optimum for each adapter type.

## Verification and evaluation

Before fitting, each job independently verifies target gradients, suffix padding invariance in training and inference, masked loss, and an exact second update after a disk round trip. Cross-arm checks compare the observed representation, valid positions, regularizers, world losses and, within each head architecture, initial actions. Rehearsal updates are discarded. Atomic checkpoints are read back before replacement at each completed data pass and every 5,000 updates. Milestones retain separate hard links.

Every 5,000 updates use the same 100 fixed starts. After each fit, 20k and 40k weights also run the 100 reserved starts used in earlier studies. Each decision executes eight commands, stopping at success or 300 commands. Success requires peak coverage strictly above 95%. Prediction diagnostics use the same archived A-1000 action stream at 5, 20, 40 and 80 simulator steps. Latent errors depend on the learned coordinate system and do not measure physical pose directly.

The primary contrasts at 40k are J3 versus J1 and J4 versus J2 for the head effect, and J2 versus J1 and J4 versus J3 for the adaptation effect. Intervals resample matched scene IDs while keeping both training seeds together. E/F use a different task objective and serve as context only. These modules rely on the pinned PushT runtime and local data. Private launchers, weights and individual episodes stay outside this directory.
