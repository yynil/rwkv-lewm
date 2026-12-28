# PushT · SmolVLA vision and Hybrid JEPA

[Protocol and code](../../experiments/smol_hybrid/README.md) · [Aggregate metrics](summary.json)

**Paused after the second full validation.** See [D with visual fine-tuning](../pusht-smol-d/README.md).

Four adapter and policy seeds share the dynamics initialization and trajectory order. The visual tower is frozen. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 96 | 2 | 64 | 0.43615 | 0.11308 | 0.57673 | 90% | 26.88 | 1556 | 0 | 0 |
| 2000 | 96 | 2 | 64 | 0.51474 | 0.15343 | 0.49683 | 90% | 26.89 | 1556 | 0 | 0 |
| 3000 | 97 | 3 | 64 | 0.36507 | 0.06861 | 0.66237 | 100% | 26.47 | 1556 | 0 | 0 |
| 4000 | 96 | 2 | 64 | 0.56247 | 0.17686 | 0.48377 | 100% | 27.37 | 1556 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
