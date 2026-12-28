# PushT · D · Full SmolVLA vision fine-tuning

[Protocol and code](../../experiments/smol_d/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The entire visual tower trains with the world model and subsequently with the Flow actor. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 1 | 1 | 64 | 0.95066 | 0.27719 | 0.18497 | 100% | 176.78 | 7908 | 0 | 0 |
| 2000 | 1 | 1 | 64 | 0.95364 | 0.28397 | 0.19084 | 100% | 174.06 | 7908 | 0 | 0 |
| 3000 | 1 | 1 | 64 | 0.95492 | 0.27906 | 0.18567 | 100% | 174.48 | 7908 | 0 | 0 |
| 4000 | 1 | 1 | 64 | 0.95409 | 0.28342 | 0.19109 | 100% | 173.37 | 7908 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
