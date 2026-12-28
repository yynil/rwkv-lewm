# PushT · D · Full SmolVLA vision fine-tuning

[Protocol and code](../../experiments/smol_d/README.md) · [Aggregate metrics](summary.json)

**Paused. The [256 px experiment](../pusht-smol256/README.md) is running from fresh initializations. No 512 px closed-loop scores are available.**

Four adapter and policy seeds share the dynamics initialization and trajectory order. The entire visual tower trains with the world model and subsequently with the Flow actor. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.

| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 33 | 1 | 64 | 0.57942 | 0.14505 | 0.43225 | 100% | 177.69 | 8373 | 0 | 0 |
| 2000 | 34 | 1 | 64 | 0.68649 | 0.20880 | 0.36483 | 100% | 176.84 | 8373 | 0 | 0 |
| 3000 | 34 | 1 | 64 | 0.58920 | 0.15892 | 0.44823 | 100% | 174.73 | 8373 | 0 | 0 |
| 4000 | 34 | 1 | 64 | 0.62290 | 0.17303 | 0.41551 | 100% | 174.18 | 8373 | 0 | 0 |

![Training curves](curves.png)

Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.
