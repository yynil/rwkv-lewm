# PushT · D · Full SmolVLA vision fine-tuning

[Protocol and code](../../experiments/smol_d/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The entire visual tower trains with the world model and subsequently with the Flow actor. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 11 | 1 | 64 | 0.77320 | 0.20823 | 0.21840 | 100% | 180.72 | 8373 | 0 | 0 |
| 2000 | 11 | 1 | 64 | 0.78148 | 0.21617 | 0.21399 | 100% | 178.13 | 8373 | 0 | 0 |
| 3000 | 11 | 1 | 64 | 0.76984 | 0.20978 | 0.22013 | 100% | 176.58 | 8373 | 0 | 0 |
| 4000 | 11 | 1 | 64 | 0.76722 | 0.21060 | 0.21592 | 100% | 175.50 | 8373 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
