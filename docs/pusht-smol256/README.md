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

World metrics average up to ten latest committed batches at the current length and chunk size. The two architectures may be at different steps. Paired counts refer to verified identical windows and anchors.

| Model | Seed | World /264 | Paired | Epoch | Length | Loss | MSE | AR64 | Clip | SFT /20k | PPO /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 1000 | 21 | 19 | 1 | 64 | 0.69167 | 0.19422 | 0.30554 | 100% | 0 | 0 |
| Full | 2000 | 21 | 19 | 1 | 64 | 0.65825 | 0.18298 | 0.32814 | 100% | 0 | 0 |
| Hybrid | 1000 | 19 | 19 | 1 | 64 | 0.67659 | 0.18770 | 0.30351 | 100% | 0 | 0 |
| Hybrid | 2000 | 19 | 19 | 1 | 64 | 0.70667 | 0.20062 | 0.28877 | 100% | 0 | 0 |

![Training curves](curves.png)

## Visual execution change at update 10

The first nine updates used 16 frames per visual chunk. Subsequent updates use 64 frames and cached position indices. The batch size, training objectives and optimizer are unchanged. For the first two seeds a disposable 16-frame update used the exact step-9 state, sample IDs and random streams of the first 64-frame update. Deltas are new minus old. These are training diagnostics. Task success requires the simulator tests above.

| Model | Seed | Δ loss | Δ MSE | Δ AR64 | Δ grad norm | Δ H energy | Δ Z energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 1000 | +0.000047 | +0.000010 | +0.000726 | -0.595821 | +0.001068 | +0.000580 |
| Full | 2000 | -0.000028 | -0.000007 | -0.000477 | -0.078003 | +0.000702 | -0.001141 |
| Hybrid | 1000 | -0.000029 | -0.000006 | -0.000888 | -0.714520 | +0.003181 | -0.000233 |
| Hybrid | 2000 | +0.000005 | +0.000006 | +0.000044 | -0.378494 | +0.000099 | -0.000885 |

## RTX 4090 timing

Exclude step 10 and the first update of each epoch. Update includes RGB loading and optimizer. Total includes the atomic checkpoint. Peak is allocated GPU memory. Validation is separate.

| Model | Length | Chunk | Batches | Update (s) | Save (s) | Total (s) | Frames/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 16 | 16 | 77.98 | 3.62 | 81.60 | 102.0 | 3529 |
| Full | 64 | 64 | 22 | 56.41 | 10.67 | 67.08 | 124.0 | 8105 |
| Hybrid | 64 | 16 | 16 | 85.90 | 3.36 | 89.26 | 93.2 | 3497 |
| Hybrid | 64 | 64 | 18 | 64.32 | 6.22 | 70.54 | 117.9 | 8104 |

Mean GPU utilization across the four RTX 4090 cards was 29.7% before the change and 47.2% afterwards. Each 101-second window includes one sample per second per card during normal training. Timing of data preparation and checkpoint writes can affect these short windows.

## Matched 512 px timing

Same model, training seed, step and window order, limited to the original chunk of 16. Values exclude saves for both sizes. These are historical comparisons across runs. Card assignments and I/O contention can vary.

| Model | Length | Matched batches | 512 (s) | 256 (s) | Speedup | 512 peak MiB | 256 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 16 | 167.37 | 77.98 | 2.15× | 8377 | 3529 |
| Hybrid | 64 | 16 | 179.29 | 85.90 | 2.09× | 8373 | 3497 |
