# Paired PushT results

Verified 25 of 25 epochs and 1,250 updates per model. Each update uses the same 512 examples, validity masks, noise and flow times in both arms.

![Loss, gradients, clipping and update time](curve.png)

## Simulator evaluation

All four groups used the same 100 starting observations and 300-step limit. Each model reproduced its first plan at both intervals.

![Success and mean peak coverage](comparison.png)

| Model | Execute | Success | Mean peak coverage | Decisions per episode | Out-of-bounds actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolVLA | 50 | 1/100 | 28.01% | 5.98 | 24 |
| Hybrid | 50 | 0/100 | 27.70% | 6.00 | 45 |
| SmolVLA | 10 | 0/100 | 37.31% | 30.00 | 20 |
| Hybrid | 10 | 4/100 | 47.22% | 29.79 | 21 |

| Contrast | A only | B only | Success Δ (pp) | Exact p | Coverage Δ (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid-50 vs SmolVLA-50 | 0 | 1 | -1 | 1 | -0.30 | [-5.00, +4.50] |
| Hybrid-10 vs SmolVLA-10 | 4 | 0 | +4 | 0.125 | +9.91 | [+2.99, +17.04] |
| SmolVLA-10 vs SmolVLA-50 | 0 | 1 | -1 | 1 | +9.30 | [+3.73, +14.76] |
| Hybrid-10 vs Hybrid-50 | 4 | 0 | +4 | 0.125 | +19.52 | [+13.09, +26.17] |

### Interpretation

The most consistent change was higher mean peak coverage when replanning every 10 actions. This schedule gave Hybrid 55 higher, 35 lower and 10 tied peak coverage scores against SmolVLA on the paired starts. Hybrid reached at least 80% coverage in 21 episodes and at least 90% in eight. Only four exceeded the 95% success threshold. The paired test for success remains inconclusive. The estimates describe a single training seed with exploratory comparisons.

All 400 episodes are included. The simulator received 110 out-of-bounds commands across 119,635 actions. On the 77 starts where all four groups stayed in bounds, the 10-action groups still recorded four Hybrid successes and zero SmolVLA successes. This subset depends on policy behavior.

For historical context, the [earlier SFT experiment](../README.md#paired-interval-results) reached 12 successes and 62.91% mean peak coverage at the 10-action interval on the same starts. The present Hybrid reached four successes and 47.22%. The layer interface, precision, loss reduction, training forward pass and schedule changed together. This comparison cannot isolate a cause for the drop.

## Training

Loss and clipping are averaged over all updates in each epoch. Update times show the slowest rank's mean GPU time. The last column includes both models, synchronization, the joint checkpoint and its verification.

The mean GPU update took 385.5 ms for SmolVLA and 247.4 ms for Hybrid. Both used cached features. The 25 paired epochs took 806.5 seconds of training time and 1,882.0 seconds including synchronization, checkpoint writes, export and verification. The final Hybrid training loss was 3.60% lower.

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
| 23 | 1150 | 0.25235 | 0.24267 | 0.0% | 0.0% | 386.0 | 248.2 | 73.9 |
| 24 | 1200 | 0.25233 | 0.24344 | 0.0% | 0.0% | 384.7 | 247.5 | 71.6 |
| 25 | 1250 | 0.25142 | 0.24237 | 0.0% | 0.0% | 387.3 | 248.2 | 100.4 |
