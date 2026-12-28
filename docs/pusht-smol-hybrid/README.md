# PushT · SmolVLA vision and Hybrid JEPA

[Protocol and code](../../experiments/smol_hybrid/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The visual tower is frozen. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 1 | 1 | 64 | 0.95070 | 0.27719 | 0.18506 | 100% | 27.80 | 1415 | 0 | 0 |
| 2000 | 1 | 1 | 64 | 0.95364 | 0.28396 | 0.19089 | 100% | 29.35 | 1415 | 0 | 0 |
| 3000 | 1 | 1 | 64 | 0.95496 | 0.27910 | 0.18565 | 100% | 27.42 | 1415 | 0 | 0 |
| 4000 | 1 | 1 | 64 | 0.95409 | 0.28342 | 0.19114 | 100% | 27.68 | 1415 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
