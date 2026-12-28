# PushT · SmolVLA vision and Hybrid JEPA

[Protocol and code](../../experiments/smol_hybrid/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The visual tower is frozen. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 2 | 1 | 64 | 0.92511 | 0.26553 | 0.18248 | 100% | 27.79 | 1556 | 0 | 0 |
| 2000 | 2 | 1 | 64 | 0.92767 | 0.27117 | 0.18359 | 100% | 28.78 | 1556 | 0 | 0 |
| 3000 | 2 | 1 | 64 | 0.93025 | 0.26607 | 0.17939 | 100% | 27.10 | 1556 | 0 | 0 |
| 4000 | 2 | 1 | 64 | 0.92765 | 0.27066 | 0.18436 | 100% | 27.58 | 1556 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
