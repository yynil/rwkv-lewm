# Goal-free SO-100 pretraining with three SADL weights

## Protocol

The schedule uses three independent runs in the order 0.01, 0.03 and 0.10. Each run has a fixed ten-epoch budget. All three use seed 1000, the same frozen 256 px visual features, a 3-to-1 RWKV and local attention Hybrid, and 64-step full backpropagation. The input contains no task goal or INTACT supervision. The optimizer is AdamW with a fixed learning rate of 5e-5 and gradient clipping at norm 1. Each update uses four shards of 32 windows with global batch statistics.

The loss keeps the one-step prediction, recursive MSE at 4, 8, 16, 32 and 64 steps with a coefficient of 0.05 each, direct prediction with a coefficient of 0.25, and SIGReg at 0.015. The SADL bridge applies its coefficient once. The training loop checks that the weighted term equals the coefficient times the raw spectral penalty. The three runs use 16,252 training episodes and 987 held-out validation episodes. Each epoch keeps 33,280 of 33,370 candidate training windows, giving 260 updates. Validation covers all 2,572 fixed windows with the original BN running statistics.

The schedule pins all 2,600 batch identities and the ordered data split. Each run starts with fresh model, optimizer and RNG state. A four-device replay after the baseline finished reproduced its logged first forward pass. The baseline did not record an initial parameter digest. The replay provides the reference for the model, optimizer and SIGReg stream. Both the 0.03 and 0.10 runs matched the replay at initialization and on the first step, including per-device random streams. Retained checkpoints include optimizer and RNG state. The schedule checks CPU, CUDA and SIGReg streams against the baseline at epochs 5, 6 and 10.

The 0.10 run resumed at update 2,283 after an interruption. After update 2,310 it switched from saving at every step to saving at the end of each epoch. The optimizer, random streams, batch identities and validation schedule were preserved.

## Progress

| SADL | Validated epochs | All checkpoints verified |
|---|---:|---|
| 0.01 | 10 | Yes |
| 0.03 | 10 | Yes |
| 0.10 | 10 | Yes |

## Training and validation spectra

Loss, one-step MSE and gradient clipping frequency are training metrics. H is the representation before projection and Z is the projected latent. Energy, effective rank and the leading component’s share of variance are computed on the validation split. The two effective ranks use the entropy of normalized covariance eigenvalues and normalized singular values, respectively.

| SADL | Epoch | Loss | Train MSE | Clipped | H energy | H cov | H SVD | H top 1 | Z energy | Z cov | Z SVD | Z top 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 1 | 0.53155 | 0.13771 | 84.2% | 154.34 | 18.03 | 128.54 | 34.35% | 85.72 | 5.45 | 77.28 | 46.64% |
| 0.01 | 2 | 0.18416 | 0.02504 | 1.9% | 135.53 | 12.94 | 116.67 | 36.22% | 75.34 | 5.63 | 56.30 | 38.48% |
| 0.01 | 3 | 0.13924 | 0.01705 | 0.0% | 148.05 | 12.60 | 115.38 | 38.67% | 76.81 | 6.60 | 52.64 | 34.95% |
| 0.01 | 4 | 0.11943 | 0.01476 | 0.0% | 143.34 | 13.29 | 116.37 | 37.59% | 68.17 | 7.05 | 52.78 | 34.88% |
| 0.01 | 5 | 0.10621 | 0.01322 | 0.0% | 141.17 | 14.12 | 117.15 | 35.91% | 60.85 | 7.49 | 53.56 | 35.03% |
| 0.01 | 6 | 0.09560 | 0.01226 | 0.0% | 131.61 | 14.18 | 116.02 | 33.95% | 53.31 | 7.78 | 52.67 | 33.76% |
| 0.01 | 7 | 0.08789 | 0.01114 | 0.0% | 134.22 | 14.32 | 115.47 | 33.45% | 49.95 | 8.16 | 53.13 | 34.35% |
| 0.01 | 8 | 0.08209 | 0.01048 | 0.0% | 136.20 | 15.14 | 115.84 | 31.78% | 47.39 | 8.75 | 53.93 | 32.88% |
| 0.01 | 9 | 0.07674 | 0.00974 | 0.0% | 134.04 | 15.69 | 115.87 | 30.89% | 42.01 | 8.96 | 54.80 | 33.04% |
| 0.01 | 10 | 0.07294 | 0.00904 | 0.0% | 135.50 | 16.01 | 115.83 | 30.55% | 42.01 | 8.94 | 54.21 | 33.57% |
| 0.03 | 1 | 0.56114 | 0.14738 | 79.6% | 153.83 | 18.93 | 130.04 | 34.10% | 85.28 | 5.88 | 80.20 | 45.42% |
| 0.03 | 2 | 0.18937 | 0.02675 | 5.8% | 137.93 | 14.45 | 119.02 | 32.47% | 75.47 | 5.97 | 58.87 | 35.70% |
| 0.03 | 3 | 0.13692 | 0.01819 | 0.0% | 145.33 | 15.22 | 119.91 | 34.08% | 72.32 | 6.96 | 56.14 | 33.52% |
| 0.03 | 4 | 0.11614 | 0.01509 | 0.0% | 136.37 | 16.38 | 121.36 | 32.22% | 63.22 | 7.30 | 55.76 | 33.38% |
| 0.03 | 5 | 0.10261 | 0.01337 | 0.4% | 133.75 | 17.46 | 122.38 | 30.91% | 55.33 | 7.70 | 56.36 | 34.72% |
| 0.03 | 6 | 0.09262 | 0.01211 | 0.0% | 127.26 | 17.80 | 122.36 | 30.44% | 47.61 | 8.01 | 56.12 | 34.20% |
| 0.03 | 7 | 0.08576 | 0.01083 | 0.0% | 133.63 | 17.81 | 121.73 | 30.30% | 47.97 | 8.12 | 55.26 | 34.32% |
| 0.03 | 8 | 0.08095 | 0.01011 | 0.0% | 132.74 | 19.03 | 122.38 | 28.33% | 42.71 | 8.67 | 56.75 | 31.45% |
| 0.03 | 9 | 0.07686 | 0.00942 | 0.0% | 133.38 | 18.80 | 121.68 | 28.66% | 38.78 | 8.86 | 57.30 | 30.34% |
| 0.03 | 10 | 0.07317 | 0.00878 | 0.0% | 137.89 | 18.82 | 121.29 | 28.76% | 40.74 | 8.80 | 55.93 | 31.70% |
| 0.10 | 1 | 0.54423 | 0.14209 | 84.6% | 151.02 | 18.44 | 129.91 | 35.57% | 82.30 | 5.54 | 80.12 | 47.27% |
| 0.10 | 2 | 0.18885 | 0.02599 | 3.5% | 146.20 | 14.85 | 122.19 | 35.63% | 74.40 | 6.08 | 61.28 | 35.80% |
| 0.10 | 3 | 0.13873 | 0.01816 | 0.0% | 150.65 | 15.58 | 123.21 | 36.55% | 69.99 | 6.90 | 58.25 | 34.65% |
| 0.10 | 4 | 0.11716 | 0.01537 | 0.0% | 148.05 | 17.03 | 124.50 | 33.95% | 61.67 | 7.51 | 58.38 | 33.88% |
| 0.10 | 5 | 0.10320 | 0.01356 | 0.0% | 148.07 | 17.64 | 124.18 | 32.29% | 55.48 | 8.04 | 58.10 | 32.70% |
| 0.10 | 6 | 0.09367 | 0.01232 | 0.0% | 141.03 | 17.91 | 123.32 | 30.16% | 48.93 | 8.52 | 57.24 | 30.37% |
| 0.10 | 7 | 0.08597 | 0.01117 | 0.0% | 144.67 | 17.90 | 122.66 | 30.04% | 47.73 | 8.66 | 56.39 | 31.00% |
| 0.10 | 8 | 0.08051 | 0.01041 | 0.0% | 144.30 | 19.17 | 123.11 | 27.28% | 44.57 | 9.24 | 56.97 | 28.59% |
| 0.10 | 9 | 0.07599 | 0.00963 | 0.0% | 139.81 | 19.01 | 122.45 | 27.27% | 39.90 | 9.25 | 56.44 | 29.71% |
| 0.10 | 10 | 0.07246 | 0.00890 | 0.0% | 141.13 | 19.12 | 122.09 | 27.06% | 40.52 | 8.90 | 55.10 | 30.99% |

## Validation prediction and action intervention

Ratios below 1 beat the corresponding static baseline. One-step persistence uses the last real observation. Direct and recursive predictions use the segment start. The history branch uses the observation at step 32 and the preceding real history. Its intervention changes only future controls. A fixed cyclic shift mismatches actions across examples. A positive shuffle percentage means larger error under mismatched actions. Ratios and changes use the mean MSE over all horizons of each branch.

| SADL | Epoch | One-step ratio | Direct ratio | Recursive ratio | History ratio | One-step shuffle | Direct shuffle | Recursive shuffle | History shuffle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 1 | 2.5111 | 1.1652 | 1.6211 | 1.3034 | +0.0046% | +0.2958% | +0.0321% | +0.1035% |
| 0.01 | 2 | 2.1465 | 1.1235 | 1.4967 | 1.2068 | +0.0475% | +0.1660% | +0.3411% | +0.2746% |
| 0.01 | 3 | 2.0872 | 1.1538 | 1.6178 | 1.2358 | +0.0344% | +0.2279% | +0.1598% | +0.2016% |
| 0.01 | 4 | 1.9991 | 1.1150 | 1.7457 | 1.1552 | +0.0093% | +0.0595% | -0.0395% | +0.1285% |
| 0.01 | 5 | 1.8341 | 1.0998 | 1.9447 | 1.1157 | +0.0214% | -0.0018% | +0.0619% | +0.0639% |
| 0.01 | 6 | 1.7411 | 1.0883 | 1.6440 | 1.0823 | +0.0017% | -0.0719% | -0.1193% | +0.0583% |
| 0.01 | 7 | 1.6992 | 1.0903 | 1.6736 | 1.0839 | +0.0228% | +0.1406% | +0.1224% | +0.2125% |
| 0.01 | 8 | 1.6942 | 1.0580 | 1.7205 | 1.0521 | -0.0015% | +0.0490% | -0.0264% | +0.1558% |
| 0.01 | 9 | 1.6979 | 1.0827 | 1.5731 | 1.0763 | +0.0247% | +0.0472% | -0.0281% | +0.1448% |
| 0.01 | 10 | 1.6134 | 1.0740 | 1.4485 | 1.0518 | +0.0123% | -0.1081% | -0.0936% | +0.0277% |
| 0.03 | 1 | 2.4160 | 1.1607 | 1.8197 | 1.3001 | -0.0013% | +0.4880% | +0.0545% | +0.2402% |
| 0.03 | 2 | 2.3009 | 1.1640 | 1.6001 | 1.2710 | +0.0540% | +0.4710% | +0.3030% | +0.3907% |
| 0.03 | 3 | 2.0788 | 1.1267 | 1.6841 | 1.1768 | +0.0405% | +0.2802% | +0.0912% | +0.2498% |
| 0.03 | 4 | 1.9242 | 1.1007 | 1.5613 | 1.0894 | +0.0148% | +0.1082% | +0.1171% | +0.2055% |
| 0.03 | 5 | 1.8624 | 1.0826 | 1.6598 | 1.0627 | +0.0250% | +0.1004% | +0.1118% | +0.1709% |
| 0.03 | 6 | 1.8896 | 1.0779 | 1.7231 | 1.0547 | +0.0201% | -0.0568% | -0.0783% | +0.0677% |
| 0.03 | 7 | 1.7988 | 1.0713 | 1.7521 | 1.0410 | +0.0164% | +0.0332% | -0.0691% | +0.1267% |
| 0.03 | 8 | 1.7455 | 1.0498 | 1.7617 | 1.0271 | -0.0138% | +0.0045% | -0.0066% | +0.1355% |
| 0.03 | 9 | 1.7075 | 1.0603 | 1.7934 | 1.0331 | +0.0155% | -0.0048% | -0.0876% | +0.1136% |
| 0.03 | 10 | 1.6405 | 1.0518 | 1.7370 | 1.0222 | +0.0007% | -0.0158% | +0.0005% | +0.0875% |
| 0.10 | 1 | 2.5839 | 1.1466 | 1.7459 | 1.2839 | +0.0051% | +0.3253% | -0.0197% | +0.1297% |
| 0.10 | 2 | 2.3065 | 1.1362 | 1.5744 | 1.2135 | +0.0396% | +0.0708% | +0.0952% | +0.2635% |
| 0.10 | 3 | 2.2573 | 1.1466 | 1.7812 | 1.2180 | +0.0329% | +0.3080% | +0.2485% | +0.2389% |
| 0.10 | 4 | 2.0843 | 1.1308 | 1.8574 | 1.1501 | +0.0342% | +0.1950% | +0.0928% | +0.2099% |
| 0.10 | 5 | 1.9373 | 1.1090 | 1.9785 | 1.1146 | +0.0365% | +0.0843% | +0.1097% | +0.1033% |
| 0.10 | 6 | 1.8114 | 1.0892 | 1.6762 | 1.0828 | +0.0198% | -0.0287% | +0.0110% | +0.0651% |
| 0.10 | 7 | 1.7910 | 1.0775 | 1.8071 | 1.0633 | +0.0292% | +0.0122% | +0.0265% | +0.0986% |
| 0.10 | 8 | 1.7351 | 1.0453 | 1.7744 | 1.0289 | +0.0363% | -0.0222% | +0.1197% | +0.0828% |
| 0.10 | 9 | 1.6755 | 1.0557 | 1.6353 | 1.0326 | +0.0325% | -0.0724% | -0.0452% | +0.0695% |
| 0.10 | 10 | 1.6260 | 1.0451 | 1.4494 | 1.0150 | +0.0200% | -0.1365% | -0.0147% | +0.0111% |

## Completed runs at epoch 10

| SADL | Branch | Correct MSE | Static MSE | Shuffled MSE | Shuffle difference | Final horizon ratio |
|---|---|---:|---:|---:|---:|---:|
| 0.01 | Observed one-step | 0.0250116 | 0.0155028 | 0.0250147 | +0.0000031 | 1.5762 |
| 0.01 | Direct, 64 steps | 0.0739066 | 0.0688120 | 0.0738267 | -0.0000799 | 1.0413 |
| 0.01 | Recursive, 64 steps | 0.0996734 | 0.0688120 | 0.0995801 | -0.0000933 | 1.4507 |
| 0.01 | With history, 32 steps | 0.0576022 | 0.0547631 | 0.0576181 | +0.0000159 | 0.9917 |
| 0.03 | Observed one-step | 0.0259228 | 0.0158017 | 0.0259230 | +0.0000002 | 1.5905 |
| 0.03 | Direct, 64 steps | 0.0748751 | 0.0711843 | 0.0748633 | -0.0000118 | 1.0261 |
| 0.03 | Recursive, 64 steps | 0.1236490 | 0.0711843 | 0.1236496 | +0.0000006 | 1.7084 |
| 0.03 | With history, 32 steps | 0.0587483 | 0.0574737 | 0.0587997 | +0.0000514 | 0.9739 |
| 0.10 | Observed one-step | 0.0233470 | 0.0143586 | 0.0233517 | +0.0000047 | 1.5887 |
| 0.10 | Direct, 64 steps | 0.0663797 | 0.0635182 | 0.0662891 | -0.0000906 | 1.0177 |
| 0.10 | Recursive, 64 steps | 0.0920643 | 0.0635182 | 0.0920507 | -0.0000136 | 1.4713 |
| 0.10 | With history, 32 steps | 0.0521425 | 0.0513712 | 0.0521483 | +0.0000058 | 0.9666 |

## Observations

In the 0.01 run, H covariance rank rose from 12.60 at epoch 3 to 16.01 at epoch 10. H singular-value rank remained close to 116 over the same interval. Z centered energy fell from 85.72 at epoch 1 to 42.01 at epoch 10. None of the four mean validation errors beat their static baselines. The last step of the history branch slightly beat the static baseline with both correct and mismatched actions. The mean recursive and direct errors changed by less than 0.11% after shuffling, in both cases favoring mismatched actions.

In an exploratory check of the first 180 paired updates, the SADL penalty was positive on 129, 135 and 22 updates at weights 0.01, 0.03 and 0.10, respectively. For every one of these checks the term was active exactly when measured capacity was below demand. These counts describe early training only. They do not measure gradient magnitude or control performance.

The [paired PushT transfer protocol](PUSHT_SFT.md) evaluates each verified parent with the same adaptation and supervised policy budgets. The 0.01 and 0.03 policies each completed 20,000 SFT updates and four simulator conditions. Their policy initialization, demonstration order and noise streams matched. All three parent models completed 2,600 updates and ten validation rounds. Checkpoint digests, optimizer steps, batch order and random streams passed the scheduled checks at epochs 5, 6 and 10. Comparisons of downstream control are deferred until all three evaluations are complete.

## Reusing the metrics

Run `python experiments/goal_free/test_sadl_metrics.py` for CPU checks. The command `python experiments/goal_free/sadl_metrics.py val-05-raw.json` reads one aggregate epoch record. The test fixture illustrates the schema. For each branch and horizon, the script returns the MSE ratio to its own static baseline, shuffled minus correct MSE and the percentage change relative to correct MSE. An undefined ratio is recorded as null.

Call `matched_deltas` on lists of summaries keyed by the three weights after checking split and window identities. It returns the difference from 0.01 for epochs available across all three weights. Higher rank, improved prediction and greater sensitivity to correct actions are separate outcomes.
