# Paired PushT results

Verified 22 of 25 epochs and 1,100 updates per model. Each update uses the same 512 examples, validity masks, noise and flow times in both arms.

![Loss, gradients, clipping and update time](curve.png)

## Simulator evaluation

The four paired simulator groups are pending verification. Training loss alone cannot establish which policy controls the object better.

## Training

Loss and clipping are averaged over all updates in each epoch. Update times show the slowest rank's mean GPU time. The last column includes both models, synchronization, the joint checkpoint and its verification.

| Epoch | Updates per model | SmolVLA loss | Hybrid loss | SmolVLA clipped | Hybrid clipped | SmolVLA ms | Hybrid ms | Epoch s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 50 | 0.68877 | 0.70188 | 10.0% | 8.0% | 390.3 | 248.2 | 76.0 |
| 2 | 100 | 0.49530 | 0.49198 | 0.0% | 0.0% | 387.2 | 248.5 | 77.0 |
| 3 | 150 | 0.45300 | 0.45886 | 0.0% | 0.0% | 389.6 | 248.7 | 84.7 |
| 4 | 200 | 0.41809 | 0.42703 | 0.0% | 0.0% | 387.0 | 248.5 | 69.1 |
| 5 | 250 | 0.39599 | 0.39761 | 0.0% | 0.0% | 385.5 | 248.0 | 70.9 |
| 6 | 300 | 0.37669 | 0.37875 | 0.0% | 0.0% | 384.2 | 246.9 | 73.0 |
| 7 | 350 | 0.35873 | 0.35632 | 0.0% | 0.0% | 386.4 | 247.5 | 76.2 |
| 8 | 400 | 0.34419 | 0.34113 | 0.0% | 0.0% | 384.7 | 247.1 | 71.8 |
| 9 | 450 | 0.33327 | 0.32655 | 0.0% | 0.0% | 385.9 | 247.4 | 71.7 |
| 10 | 500 | 0.31930 | 0.31197 | 0.0% | 0.0% | 384.4 | 246.3 | 71.1 |
| 11 | 550 | 0.30789 | 0.30151 | 0.0% | 0.0% | 383.9 | 246.9 | 93.7 |
| 12 | 600 | 0.29749 | 0.28965 | 0.0% | 0.0% | 384.5 | 247.0 | 71.6 |
| 13 | 650 | 0.28881 | 0.28139 | 0.0% | 0.0% | 384.8 | 246.6 | 72.2 |
| 14 | 700 | 0.28025 | 0.27318 | 0.0% | 0.0% | 383.8 | 246.6 | 75.8 |
| 15 | 750 | 0.27417 | 0.26585 | 0.0% | 0.0% | 382.9 | 246.7 | 71.2 |
| 16 | 800 | 0.26679 | 0.25821 | 0.0% | 0.0% | 385.3 | 246.6 | 72.2 |
| 17 | 850 | 0.26529 | 0.25662 | 0.0% | 0.0% | 384.2 | 247.4 | 72.6 |
| 18 | 900 | 0.26004 | 0.25145 | 0.0% | 0.0% | 383.9 | 246.8 | 79.1 |
| 19 | 950 | 0.25866 | 0.24930 | 0.0% | 0.0% | 384.6 | 246.9 | 71.2 |
| 20 | 1000 | 0.25664 | 0.24670 | 0.0% | 0.0% | 385.4 | 247.2 | 71.6 |
| 21 | 1050 | 0.25489 | 0.24545 | 0.0% | 0.0% | 384.8 | 247.8 | 72.8 |
| 22 | 1100 | 0.25304 | 0.24298 | 0.0% | 0.0% | 387.4 | 247.3 | 70.6 |
