# PushT imitation learning with live visual histories

[Progress](PROGRESS.md) · [Readout A control](../PROGRESS.md)

The new queue runs after all eight readout fits and both evaluation panels pass their independent audit. The planned RL factorial is on hold. No policy-gradient updates, replay of successful actions, critic, GAE, or auxiliary world-model loss enter these fits.

| Arm | Trainable path | Parameters |
|---|---|---:|
| A | Native flow expert, projections and readout adapter on a frozen trunk | 99,917,856 |
| E | A plus the full visual tower. The world pathway stops gradients at its readout | 186,350,880 |
| F | All active policy parameters, including the tower, connector, text embeddings, normalized prefix K/V, Hybrid encoder, projector, action encoding, dynamics, adapter and flow expert | 271,478,862 |

Both use A's direct visual tokens and 16 world residuals. F ties the lifting matrices to the current encoder weights. Pretraining-only prediction heads, unused prefix queries, first-layer V mixing and the post-tap final norm are outside the action loss. BatchNorm running statistics stay fixed. The affine parameters on the active F path train. This is a joint unfreezing test. An F advantage alone cannot identify which extra component helped.

## Pairing

Each of two seeds starts both arms from the original A initialization. One independent fit runs per card. Each consumes the same 206 PushT demonstrations and 25,650 frames. For each query at time t we re-encode the RGB observations from the same episode at t mod 5 through t. Only completed five-command segments enter history. The current query has zero displacement. In F the fused causal scan and recomputed historical visual activations receive gradients across the full prefix. Splitting the image computation into chunks of 24 leaves the logical batch at 32. Every logged interval checks sample order, padding masks, flow noise, time draws and learning rate against A.

Each fit runs 40,000 AdamW updates with A's 1,000-step warmup and 20,000-step rate restart. Moment estimates continue through the boundary. Each checkpoint stores the active weights, optimizer state, RNG, counters and stream digest. Readback verification precedes atomic replacement. Before starting, workers must match initial features and first loss by seed and reproduce update two exactly after reload.

## Outcomes

The primary comparison is F versus E on the same starts at 40k. A is a secondary reference. Policies predict 50 actions and execute 8 per decision. Every 5k updates run 100 fixed scenes. After fitting, the 20k and 40k checkpoints also run 100 reserved scenes used in earlier studies. Success requires peak target overlap strictly above 95% within 300 commands. We report the number reaching 90%, conversion, stalls and slips. Bootstrap intervals resample scene IDs with both training seeds kept together. They describe scene variation conditional on those two fits.

World prediction is measured separately. Use the same recorded 40k A trajectories from seed 1000 for both arms on each panel. At reset forecast 5, 20, 40 or 80 simulator steps, using only the recorded relative commands as known controls. For each horizon use every scene long enough, with a cyclic permutation among those same scenes as the shuffled control. Report recursive and direct latent MSE, persistence, centered energy and entropy effective rank. Frozen prediction heads can lose calibration as features change. The normalized errors measure latent predictability, not physical pose accuracy. No evaluation frames enter the optimizer.

Run the offline checks with the sibling readout and baseline modules on PYTHONPATH. The worker and per-stage verification reuse the existing guarded runtime. Only aggregate results and the public experiment code are mirrored.
