# PushT · 20k to 40k continuation

[Protocol](STUDY40.md) · [Original 20k results](STUDY20_PROGRESS.md)

![Training, learning rate and simulator results](study40.png)

All four continuations and 2,400 additional simulator episodes passed verification.

| Policy | Update | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 40,000 | 200 | 0.05033 | 1.023 | 0.0% | 2.5e-06 |
| Hybrid-1000 | 40,000 | 200 | 0.05347 | 1.045 | 0.0% | 2.5e-06 |
| SmolVLA-2000 | 40,000 | 200 | 0.04955 | 0.998 | 0.0% | 2.5e-06 |
| Hybrid-2000 | 40,000 | 200 | 0.05292 | 1.040 | 0.0% | 2.5e-06 |

The vertical line marks the continuation. Training curves show weighted windows of up to 200 updates. The dotted success reference is 42%.

All four runs reloaded the original AdamW moments and reproduced update 20,001 twice.

- Seed 1000 matches on samples, masks, noise and flow times through update 40,000.
- Seed 2000 matches on samples, masks, noise and flow times through update 40,000.

## Original starts · 1000–1099

| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |
| ---: | --- | ---: | ---: | ---: |
| 20,000 | SmolVLA-1000 | 39/100 | 30.0%–48.8% | 84.14% |
| 20,000 | Hybrid-1000 | 42/100 | 32.8%–51.8% | 80.36% |
| 20,000 | SmolVLA-2000 | 38/100 | 29.1%–47.8% | 82.94% |
| 20,000 | Hybrid-2000 | 40/100 | 30.9%–49.8% | 78.47% |
| 25,000 | SmolVLA-1000 | 46/100 | 36.6%–55.7% | 85.62% |
| 25,000 | Hybrid-1000 | 41/100 | 31.9%–50.8% | 82.09% |
| 25,000 | SmolVLA-2000 | 47/100 | 37.5%–56.7% | 80.31% |
| 25,000 | Hybrid-2000 | 46/100 | 36.6%–55.7% | 80.69% |
| 30,000 | SmolVLA-1000 | 40/100 | 30.9%–49.8% | 83.55% |
| 30,000 | Hybrid-1000 | 40/100 | 30.9%–49.8% | 81.72% |
| 30,000 | SmolVLA-2000 | 49/100 | 39.4%–58.7% | 83.59% |
| 30,000 | Hybrid-2000 | 31/100 | 22.8%–40.6% | 80.99% |
| 35,000 | SmolVLA-1000 | 48/100 | 38.5%–57.7% | 83.08% |
| 35,000 | Hybrid-1000 | 41/100 | 31.9%–50.8% | 82.68% |
| 35,000 | SmolVLA-2000 | 40/100 | 30.9%–49.8% | 82.21% |
| 35,000 | Hybrid-2000 | 39/100 | 30.0%–48.8% | 79.30% |
| 40,000 | SmolVLA-1000 | 39/100 | 30.0%–48.8% | 82.59% |
| 40,000 | Hybrid-1000 | 46/100 | 36.6%–55.7% | 81.65% |
| 40,000 | SmolVLA-2000 | 47/100 | 37.5%–56.7% | 83.65% |
| 40,000 | Hybrid-2000 | 44/100 | 34.7%–53.8% | 80.57% |

### Two-seed means

- SmolVLA went from 38.5% to 43.0% success and from 83.54% to 83.12% mean peak coverage.
- Hybrid went from 41.0% to 45.0% success and from 79.42% to 81.11% mean peak coverage.

| Paired change | Success, pp (95% interval) | Peak coverage, pp (95% interval) |
| --- | ---: | ---: |
| SmolVLA 40k minus 20k | +4.50 [-4.50, +13.51] | -0.42 [-4.52, +3.93] |
| Hybrid 40k minus 20k | +4.00 [-4.50, +12.50] | +1.69 [-1.52, +5.15] |
| Hybrid minus SmolVLA at 40k | +2.00 [-6.50, +11.00] | -2.01 [-6.18, +2.25] |

## New starts · 73000–73099

| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |
| ---: | --- | ---: | ---: | ---: |
| 20,000 | SmolVLA-1000 | 47/100 | 37.5%–56.7% | 83.18% |
| 20,000 | Hybrid-1000 | 36/100 | 27.3%–45.8% | 80.05% |
| 20,000 | SmolVLA-2000 | 41/100 | 31.9%–50.8% | 84.47% |
| 20,000 | Hybrid-2000 | 35/100 | 26.4%–44.7% | 81.72% |
| 40,000 | SmolVLA-1000 | 39/100 | 30.0%–48.8% | 87.18% |
| 40,000 | Hybrid-1000 | 45/100 | 35.6%–54.8% | 82.55% |
| 40,000 | SmolVLA-2000 | 39/100 | 30.0%–48.8% | 86.96% |
| 40,000 | Hybrid-2000 | 42/100 | 32.8%–51.8% | 79.50% |

### Two-seed means

- SmolVLA went from 44.0% to 39.0% success and from 83.82% to 87.07% mean peak coverage.
- Hybrid went from 35.5% to 43.5% success and from 80.89% to 81.02% mean peak coverage.

| Paired change | Success, pp (95% interval) | Peak coverage, pp (95% interval) |
| --- | ---: | ---: |
| SmolVLA 40k minus 20k | -5.00 [-14.00, +4.00] | +3.25 [+0.13, +6.42] |
| Hybrid 40k minus 20k | +8.00 [-1.00, +17.00] | +0.14 [-3.58, +3.93] |
| Hybrid minus SmolVLA at 40k | +4.50 [-4.50, +13.50] | -6.05 [-9.95, -2.28] |

The 20k scores on original starts come from the completed study. Training seeds share the same 100 starts within each set. Paired intervals resample starts and keep both training seeds together. They condition on the two trained seeds.

## Interpretation

Hybrid improved on both sets of starts. On the reserved set its two seeds gained nine and seven successes per 100 respectively. SmolVLA gained on the original starts and lost five percentage points on average on the reserved set. The 95% paired intervals for the changes in success include zero, as does the 40k difference between policies. These two training seeds leave the success ranking uncertain.

On the reserved starts at 40k, Hybrid cleared the 95% threshold more often, yet averaged 6.05 percentage points less peak coverage. In a descriptive breakdown across the two fits, 14% of Hybrid episodes and 6% of SmolVLA episodes stayed below 50% peak coverage. Another 25.5% of Hybrid episodes and 37% of SmolVLA episodes peaked between 90% and 95% inclusive. These frequencies help explain why the two metrics rank the models differently.

The [published frozen 40k comparison](https://arxiv.org/pdf/2612.05650v1#page=7) used a single schedule spanning training and reported 45% ± 6%. Our second schedule rose from the completed 20k fit for 500 updates and then decayed. Hybrid matched that reference mean on the original starts. This experiment measures continuation on PushT and does not isolate a causal effect of recurrent memory or test transfer to other tasks.
