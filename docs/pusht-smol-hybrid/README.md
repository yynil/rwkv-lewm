# PushT · SmolVLA vision and Hybrid JEPA

[Protocol and code](../../experiments/smol_hybrid/README.md) · [Aggregate metrics](summary.json)

Four adapter and policy seeds share the dynamics initialization and trajectory order. The visual tower is frozen. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 43 | 1 | 64 | 0.65156 | 0.19800 | 0.39699 | 100% | 26.65 | 1556 | 0 | 0 |
| 2000 | 42 | 1 | 64 | 0.62558 | 0.19212 | 0.40393 | 100% | 27.23 | 1556 | 0 | 0 |
| 3000 | 43 | 1 | 64 | 0.58241 | 0.17061 | 0.45509 | 100% | 26.45 | 1556 | 0 | 0 |
| 4000 | 42 | 1 | 64 | 0.62889 | 0.19238 | 0.39557 | 100% | 26.80 | 1556 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
