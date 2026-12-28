# PushT · D · Full SmolVLA vision fine-tuning

[Protocol and code](../../experiments/smol_d/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The entire visual tower trains with the world model and subsequently with the Flow actor. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 20 | 1 | 64 | 0.66334 | 0.17970 | 0.31287 | 100% | 179.69 | 8373 | 0 | 0 |
| 2000 | 20 | 1 | 64 | 0.68937 | 0.19755 | 0.29133 | 100% | 177.09 | 8373 | 0 | 0 |
| 3000 | 21 | 1 | 64 | 0.60904 | 0.16119 | 0.34798 | 100% | 175.40 | 8373 | 0 | 0 |
| 4000 | 21 | 1 | 64 | 0.67411 | 0.19099 | 0.31162 | 100% | 174.17 | 8373 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
