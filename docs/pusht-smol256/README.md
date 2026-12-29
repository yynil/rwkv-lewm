# PushT · 256 px · Full vs 3:1 Hybrid

[Experiment](../../experiments/smol256/README.md) · [Aggregate results](summary.json) · [512 Full](../pusht-smol-full/README.md) · [512 Hybrid](../pusht-smol-d/README.md)

Both 512 px runs are paused before control evaluation. Missing scores are unavailable. The 256 px models start from the pretrained tower with fresh optimizer states.

**[Seed 1000 SADL screen](sadl-screen/README.md)** · Finish the four current world jobs first. The remaining seeds, SFT and PPO are paused pending review.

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
| Full | 1000 | 238 | 226 | 8 | 256 | 0.17753 | 0.02589 | 0.23510 | 90% | 0 | 0 |
| Full | 2000 | 236 | 225 | 8 | 256 | 0.16950 | 0.02439 | 0.24510 | 100% | 0 | 0 |
| Hybrid | 1000 | 226 | 226 | 7 | 256 | 0.16709 | 0.02432 | 0.19714 | 90% | 0 | 0 |
| Hybrid | 2000 | 225 | 225 | 7 | 256 | 0.17814 | 0.02602 | 0.25485 | 100% | 0 | 0 |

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
| Full | 64 | 64 | overlap | 223 | 52.41 | 2.50 | 54.90 | 151.5 | 8112 |
| Full | 128 | 64 | overlap | 138 | 82.41 | 1.73 | 84.14 | 196.3 | 8164 |
| Full | 256 | 64 | overlap | 38 | 144.96 | 1.97 | 146.93 | 223.9 | 14941 |
| Hybrid | 64 | 16 | sync | 16 | 85.90 | 3.36 | 89.26 | 93.2 | 3497 |
| Hybrid | 64 | 64 | sync | 32 | 64.24 | 12.59 | 76.83 | 108.3 | 8104 |
| Hybrid | 64 | 64 | overlap | 230 | 61.31 | 2.08 | 63.39 | 131.2 | 8095 |
| Hybrid | 128 | 64 | overlap | 138 | 90.27 | 1.84 | 92.10 | 179.3 | 8154 |
| Hybrid | 256 | 64 | overlap | 17 | 162.31 | 1.32 | 163.63 | 201.0 | 8590 |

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
| Full | 1000 | 7 | raw | 0.02813 | 0.07609 | 0.12268 | 0.47473 | 1.33937 | 6.19311 | 5.10535 |
| Full | 1000 | 7 | cal | 0.02642 | 0.07440 | 0.12120 | 0.52030 | 1.31006 | 6.19311 | 5.09148 |
| Full | 2000 | 7 | raw | 0.02469 | 0.08323 | 0.13929 | 0.49794 | 1.38421 | 6.18468 | 5.11772 |
| Full | 2000 | 7 | cal | 0.02457 | 0.08331 | 0.13974 | 0.77365 | 1.38718 | 6.18468 | 5.10328 |
| Hybrid | 1000 | 6 | raw | 0.02605 | 0.08492 | 0.14966 | 0.26629 | 1.37640 | 6.19418 | 5.05134 |
| Hybrid | 1000 | 6 | cal | 0.02444 | 0.08423 | 0.14839 | 0.63442 | 1.36093 | 6.19418 | 5.04586 |
| Hybrid | 2000 | 6 | raw | 0.02835 | 0.07857 | 0.13173 | 0.50001 | 1.35367 | 6.21187 | 5.20253 |
| Hybrid | 2000 | 6 | cal | 0.02610 | 0.07642 | 0.12996 | 0.60895 | 1.31728 | 6.21187 | 5.19780 |

Mean GPU utilization across the four RTX 4090 cards was 29.7% before the 16 to 64 chunk change and 47.2% afterwards. Each 101-second window includes one sample per second per card during normal training. Timing of data preparation and checkpoint writes can affect these short windows.

## Matched 512 px timing

Same model, training seed, step and window order, limited to the original chunk of 16. Values exclude saves for both sizes. These are historical comparisons across runs. Card assignments and I/O contention can vary.

| Model | Length | Matched batches | 512 (s) | 256 (s) | Speedup | 512 peak MiB | 256 peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 64 | 16 | 167.37 | 77.98 | 2.15× | 8377 | 3529 |
| Hybrid | 64 | 16 | 179.29 | 85.90 | 2.09× | 8373 | 3497 |
