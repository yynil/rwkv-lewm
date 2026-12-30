# PushT frozen-vision SFT · 20,000 updates

[Training design and verification](STUDY20.md)

![Training loss, gradient norms, success and coverage](study20.png)

All four policies completed training and evaluation.

| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 20,000 | 200 | 0.05808 | 0.992 | 0.0% | 2.5e-06 |
| Hybrid-1000 | 20,000 | 200 | 0.06162 | 1.022 | 0.0% | 2.5e-06 |
| SmolVLA-2000 | 20,000 | 200 | 0.05931 | 1.007 | 0.0% | 2.5e-06 |
| Hybrid-2000 | 20,000 | 200 | 0.06380 | 1.059 | 0.0% | 2.5e-06 |

The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.

- Seed 1000 has matching frame order, masks, flow noise and times through update 20,000.
- Seed 2000 has matching frame order, masks, flow noise and times through update 20,000.

## Fixed-start closed loop

| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |
| ---: | --- | ---: | ---: | ---: |
| 5,000 | SmolVLA-1000 | 5/100 | 2.2%–11.2% | 57.81% |
| 5,000 | Hybrid-1000 | 3/100 | 1.0%–8.5% | 56.34% |
| 5,000 | SmolVLA-2000 | 3/100 | 1.0%–8.5% | 45.76% |
| 5,000 | Hybrid-2000 | 4/100 | 1.6%–9.8% | 56.11% |
| 10,000 | SmolVLA-1000 | 35/100 | 26.4%–44.7% | 81.81% |
| 10,000 | Hybrid-1000 | 32/100 | 23.7%–41.7% | 81.28% |
| 10,000 | SmolVLA-2000 | 39/100 | 30.0%–48.8% | 80.23% |
| 10,000 | Hybrid-2000 | 27/100 | 19.3%–36.4% | 70.46% |
| 15,000 | SmolVLA-1000 | 41/100 | 31.9%–50.8% | 84.10% |
| 15,000 | Hybrid-1000 | 43/100 | 33.7%–52.8% | 83.33% |
| 15,000 | SmolVLA-2000 | 36/100 | 27.3%–45.8% | 82.40% |
| 15,000 | Hybrid-2000 | 42/100 | 32.8%–51.8% | 77.05% |
| 20,000 | SmolVLA-1000 | 39/100 | 30.0%–48.8% | 84.14% |
| 20,000 | Hybrid-1000 | 42/100 | 32.8%–51.8% | 80.36% |
| 20,000 | SmolVLA-2000 | 38/100 | 29.1%–47.8% | 82.94% |
| 20,000 | Hybrid-2000 | 40/100 | 30.9%–49.8% | 78.47% |

## Hybrid minus SmolVLA on paired starts

| Seed / update | Hybrid only | SmolVLA only | Exact paired p | Peak difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1000/5000 | 3 | 5 | 0.7266 | -1.47 | [-8.90, +5.87] |
| 1000/10000 | 18 | 21 | 0.7493 | -0.53 | [-7.10, +6.24] |
| 1000/15000 | 22 | 20 | 0.8776 | -0.76 | [-6.27, +4.58] |
| 1000/20000 | 21 | 18 | 0.7493 | -3.77 | [-10.31, +2.65] |
| 2000/5000 | 4 | 3 | 1 | +10.35 | [+2.80, +17.63] |
| 2000/10000 | 12 | 24 | 0.06525 | -9.77 | [-16.80, -3.01] |
| 2000/15000 | 25 | 19 | 0.4514 | -5.35 | [-12.05, +1.31] |
| 2000/20000 | 17 | 15 | 0.8601 | -4.48 | [-10.88, +1.80] |

## Final checkpoint

- SmolVLA reached 38.5% mean success (39 and 38 per 100) and 83.54% mean peak coverage. The difference from 42% is -3.5 percentage points.
- Hybrid reached 41.0% mean success (42 and 40 per 100) and 79.42% mean peak coverage. The difference from 42% is -1.0 percentage points.

Both seeds reuse the same starts. Intervals describe starts within a training seed. Comparisons across checkpoints are exploratory.

## Interpretation

At the prespecified 20,000-update endpoint, Hybrid succeeded on 2.5 percentage points more starts on average, with gains of three and two successes per 100 in the respective seeds. Both paired tests were inconclusive. SmolVLA had 4.12 percentage points higher mean peak coverage. Among each policy's own unsuccessful episodes, mean peak coverage was 75.62% for SmolVLA and 67.95% for Hybrid. The sets of failed episodes differ, so that comparison is descriptive.

Hybrid reached 42.5% at 15,000 updates and ended at 41.0%. Both final averages fell below the 42% reference. These two seeds do not establish a reliable advantage for either backbone.
