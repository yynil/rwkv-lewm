# PushT · 256 px · Full vs 3:1 Hybrid

[Experiment](../../experiments/smol256/README.md) · [Aggregate results](summary.json) · [512 Full](../pusht-smol-full/README.md) · [512 Hybrid](../pusht-smol-d/README.md)

Both 512 px runs are paused before control evaluation. Missing scores are unavailable. The 256 px models start from the pretrained tower with fresh optimizer states.

## Simulator success

Primary endpoint is clean SFT at 20k updates. Each entry requires all four training seeds and 100 identical starts per seed. Values give the mean and sample SD in percent. Differences are paired by seed and start and reported in percentage points.

| Stage | Condition | Full 256 | Hybrid 256 | Hybrid − Full | Full 256 − 512 | Hybrid 256 − 512 |
|---|---|---:|---:|---:|---:|---:|
| SFT | clean | — | — | — | — | — |
| SFT | dark | — | — | — | — | — |
| SFT | shadow | — | — | — | — | — |
| SFT | noise | — | — | — | — | — |
| PPO | clean | — | — | — | — | — |
| PPO | dark | — | — | — | — | — |
| PPO | shadow | — | — | — | — | — |
| PPO | noise | — | — | — | — | — |

## Training

World metrics average up to ten latest committed batches at the current length. The two architectures may be at different steps. Paired counts refer to verified identical windows and anchors.

| Model | Seed | World /264 | Paired | Epoch | Length | Loss | MSE | AR64 | Clip | SFT /20k | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 1000 | 3 | 3 | 1 | 64 | 0.90299 | 0.25763 | 0.18184 | 100% | 0 | 0 |
| Full | 2000 | 3 | 3 | 1 | 64 | 0.89877 | 0.25969 | 0.18287 | 100% | 0 | 0 |
| Hybrid | 1000 | 3 | 3 | 1 | 64 | 0.90287 | 0.25731 | 0.18258 | 100% | 0 | 0 |
| Hybrid | 2000 | 3 | 3 | 1 | 64 | 0.89885 | 0.25972 | 0.18358 | 100% | 0 | 0 |

![Training curves](curves.png)

## RTX 4090 timing

Exclude the first update of each epoch. Update includes RGB loading and optimizer. Total includes the atomic checkpoint. Peak is allocated GPU memory. Validation is separate.

| Model | Length | Batches | Update (s) | Save (s) | Total (s) | Frames/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 4 | 77.11 | 2.68 | 79.79 | 104.3 | 3529 |
| Hybrid | 64 | 4 | 86.97 | 2.75 | 89.72 | 92.7 | 3497 |

## Matched 512 px timing

Same model, training seed, step and window order. Values exclude saves for both sizes. These are historical comparisons across runs. Card assignments and I/O contention can vary.

| Model | Length | Matched batches | 512 (s) | 256 (s) | Speedup | 512 peak MiB | 256 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 4 | 166.95 | 77.11 | 2.17× | 8377 | 3529 |
| Hybrid | 64 | 4 | 182.11 | 86.97 | 2.09× | 8373 | 3497 |
