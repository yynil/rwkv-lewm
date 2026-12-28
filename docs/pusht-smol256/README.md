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
| Full | 1000 | 98 | 90 | 3 | 64 | 0.46807 | 0.09465 | 0.54197 | 100% | 0 | 0 |
| Full | 2000 | 96 | 88 | 2 | 64 | 0.38498 | 0.05286 | 0.63717 | 100% | 0 | 0 |
| Hybrid | 1000 | 90 | 90 | 2 | 64 | 0.36801 | 0.04143 | 0.73063 | 100% | 0 | 0 |
| Hybrid | 2000 | 88 | 88 | 2 | 64 | 0.36962 | 0.04433 | 0.69831 | 100% | 0 | 0 |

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

Separate synchronous and overlapped I/O. Exclude update 10, epoch starts and cold asynchronous loads. Update includes exposed loading and any optimizer wait for the previous write. Save counts blocking time including snapshot creation and any epoch-end drain. Disk writes run concurrently in overlap mode. Cycle is foreground time per update. Validation is separate. Peak is allocated GPU memory.

| Model | Length | Chunk | I/O | Batches | Update (s) | Save (s) | Cycle (s) | Frames/s | Peak MiB |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Full | 64 | 16 | sync | 16 | 77.98 | 3.62 | 81.60 | 102.0 | 3529 |
| Full | 64 | 64 | sync | 39 | 56.18 | 14.78 | 70.96 | 117.3 | 8105 |
| Full | 64 | 64 | overlap | 130 | 52.57 | 2.87 | 55.45 | 150.1 | 8112 |
| Hybrid | 64 | 16 | sync | 16 | 85.90 | 3.36 | 89.26 | 93.2 | 3497 |
| Hybrid | 64 | 64 | sync | 32 | 64.24 | 12.59 | 76.83 | 108.3 | 8104 |
| Hybrid | 64 | 64 | overlap | 122 | 59.86 | 2.00 | 61.86 | 134.5 | 8095 |

## Live I/O comparison on four RTX 4090 cards

Three consecutive matched 64-transition batches per model and I/O mode after warmup. Timing starts when the training thread requests the first batch and ends after the third durable checkpoint. GPU busy is time-weighted and includes data and I/O stalls. The summary records polling gaps and raw means. Each model uses different seeds and devices for the two modes. [Method](../../experiments/smol256/README.md#overlapping-rgb-loading-and-checkpoint-writes)

| Model | Steps | I/O | Seconds/batch | Frames/s | GPU busy | RGB wait (s) | Blocking save (s) | Throughput gain |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Full | 29–31 | sync | 79.33 | 104.9 | 38.1% | 10.565 | 23.42 | — |
| Full | 29–31 | overlap | 57.02 | 145.9 | 57.8% | 0.000 | 1.12 | +39.1% |
| Hybrid | 26–28 | sync | 77.33 | 107.6 | 39.7% | 10.518 | 11.90 | — |
| Hybrid | 26–28 | overlap | 60.90 | 136.6 | 52.6% | 0.000 | 1.18 | +27.0% |

## Latest validation on 111 held-out paths

Raw BN uses the online buffers. Calibrated BN uses only training trajectories. Each row covers 56,832 transitions. Compare MSE with the same model’s baselines.

| Model | Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 1000 | 2 | raw | 0.11434 | 0.02469 | 0.11445 | 0.65655 | 0.83780 | 6.03826 | 5.38107 |
| Full | 1000 | 2 | cal | 0.08256 | 0.02198 | 0.08268 | 0.61259 | 0.74299 | 6.03826 | 5.44008 |
| Full | 2000 | 2 | raw | 0.05976 | 0.01880 | 0.06023 | 0.82415 | 0.96077 | 5.33110 | 4.79367 |
| Full | 2000 | 2 | cal | 0.04846 | 0.01777 | 0.04894 | 0.78503 | 0.90916 | 5.33110 | 4.83056 |
| Hybrid | 1000 | 1 | raw | 0.15683 | 0.02659 | 0.15684 | 0.58975 | 0.75001 | 6.88975 | 6.00317 |
| Hybrid | 1000 | 1 | cal | 0.11805 | 0.02383 | 0.11806 | 0.53647 | 0.64901 | 6.88975 | 6.20826 |
| Hybrid | 2000 | 1 | raw | 0.16703 | 0.02974 | 0.16705 | 0.53405 | 0.70387 | 8.04385 | 6.54010 |
| Hybrid | 2000 | 1 | cal | 0.12869 | 0.02809 | 0.12871 | 0.52023 | 0.63976 | 8.04385 | 6.70944 |

Mean GPU utilization across the four RTX 4090 cards was 29.7% before the 16 to 64 chunk change and 47.2% afterwards. Each 101-second window includes one sample per second per card during normal training. Timing of data preparation and checkpoint writes can affect these short windows.

## Matched 512 px timing

Same model, training seed, step and window order, limited to the original chunk of 16. Values exclude saves for both sizes. These are historical comparisons across runs. Card assignments and I/O contention can vary.

| Model | Length | Matched batches | 512 (s) | 256 (s) | Speedup | 512 peak MiB | 256 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 16 | 167.37 | 77.98 | 2.15× | 8377 | 3529 |
| Hybrid | 64 | 16 | 179.29 | 85.90 | 2.09× | 8373 | 3497 |
