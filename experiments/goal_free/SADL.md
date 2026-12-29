# Goal-free SO-100 pretraining with three SADL weights

## Protocol

The baseline uses SADL 0.01. Two independent runs at 0.03 and 0.10 are queued in that order. Each run has a fixed ten-epoch budget. All three use seed 1000, the same frozen 256 px visual features, a 3-to-1 RWKV and local attention Hybrid, and 64-step full backpropagation. The input contains no task goal or INTACT supervision. The optimizer is AdamW with a fixed learning rate of 5e-5 and gradient clipping at norm 1. Each update uses four shards of 32 windows with global batch statistics.

The loss keeps the one-step prediction, recursive MSE at 4, 8, 16, 32 and 64 steps with a coefficient of 0.05 each, direct prediction with a coefficient of 0.25, and SIGReg at 0.015. The SADL bridge applies its coefficient once. The training loop checks that the weighted term equals the coefficient times the raw spectral penalty. The current baseline and future variants use 16,252 training episodes and 987 held-out validation episodes. Each epoch keeps 33,280 of 33,370 candidate training windows, giving 260 updates. Validation covers all 2,572 fixed windows with the original BN running statistics.

The schedule pins all 2,600 batch identities and the ordered data split. New runs start with fresh model, optimizer and RNG state. The baseline did not record an initial parameter digest. A four-device replay of its first batch is scheduled after the baseline finishes. It checks the original logged forward values and supplies a reference digest for both new runs. Each training process retains its own atomic checkpoints, including optimizer and per-rank RNG state. The comparison checks CPU, CUDA and independent SIGReg projection streams against the baseline at epochs 5, 6 and 10.

## Interim baseline at epoch 8

Only the 0.01 run has results in this snapshot. The table reports training loss and prediction MSE, then validation effective ranks before projection (H) and after projection (Z). The covariance and singular value columns use entropy effective rank on normalized covariance eigenvalues and normalized singular values, respectively.

| Epoch | Train loss | Train one-step MSE | H cov | H SVD | Z cov | Z SVD | H top 1 | Z top 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.53155 | 0.13771 | 18.03 | 128.54 | 5.45 | 77.28 | 34.35% | 46.64% |
| 2 | 0.18416 | 0.02504 | 12.94 | 116.67 | 5.63 | 56.30 | 36.22% | 38.48% |
| 3 | 0.13924 | 0.01705 | 12.60 | 115.38 | 6.60 | 52.64 | 38.67% | 34.95% |
| 4 | 0.11943 | 0.01476 | 13.29 | 116.37 | 7.05 | 52.78 | 37.59% | 34.88% |
| 5 | 0.10621 | 0.01322 | 14.12 | 117.15 | 7.49 | 53.56 | 35.91% | 35.03% |
| 6 | 0.09560 | 0.01226 | 14.18 | 116.02 | 7.78 | 52.67 | 33.95% | 33.76% |
| 7 | 0.08789 | 0.01114 | 14.32 | 115.47 | 8.16 | 53.13 | 33.45% | 34.35% |
| 8 | 0.08209 | 0.01048 | 15.14 | 115.84 | 8.75 | 53.93 | 31.78% | 32.88% |

Validation errors below are averaged over each branch’s horizons at epoch 8. One-step persistence uses the last real observation at each step. Direct and recursive predictions share the segment start as a static anchor. The history branch uses the observation at step 32 and the preceding real history. Its action intervention changes only future controls. Matched validation chunks apply the same cyclic shift of action sequences across examples.

| Branch | Correct MSE | Static MSE | Ratio | Shuffled MSE | Change after shuffle |
|---|---:|---:|---:|---:|---:|
| Observed one-step | 0.0284409 | 0.0167868 | 1.6942 | 0.0284405 | -0.0015% |
| Direct, 64 steps | 0.0811973 | 0.0767481 | 1.0580 | 0.0812371 | +0.0490% |
| Recursive, 64 steps | 0.1320478 | 0.0767481 | 1.7205 | 0.1320129 | -0.0264% |
| With history, 32 steps | 0.0637048 | 0.0605503 | 1.0521 | 0.0638041 | +0.1558% |

H covariance rank rose after epoch 3. The singular-value rank remained close to 116, and Z centered energy fell from 60.85 at epoch 5 to 47.39 at epoch 8. No gradient clipping occurred in epochs 3 through 8.

All four mean prediction errors still exceed the corresponding static baseline. At the final step of the history branch, the error ratio fell to 0.9942 with correct actions and 0.9955 with mismatched actions. Both are slightly below 1. This single horizon does not establish reliable action use. Conclusions about the effect of changing SADL require matched epochs in all three runs. This single-seed comparison has no closed-loop results.

## Reusing the metrics

Run `python experiments/goal_free/test_sadl_metrics.py` for CPU checks. The command `python experiments/goal_free/sadl_metrics.py val-05-raw.json` reads one aggregate epoch record. The test fixture illustrates the schema. For each branch and horizon, the script returns the MSE ratio to its own static baseline, shuffled minus correct MSE and the percentage change relative to correct MSE. An undefined ratio is recorded as null.

Call `matched_deltas` on lists of summaries keyed by the three weights after checking split and window identities. It returns the difference from 0.01 for epochs available across all three weights. Higher rank, improved prediction and greater sensitivity to correct actions are separate outcomes.
