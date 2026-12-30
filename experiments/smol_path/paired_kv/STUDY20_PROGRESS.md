# PushT frozen-vision SFT · 20,000 updates

[Training design and verification](STUDY20.md)

![Training loss, gradient norms, success and coverage](study20.png)

This snapshot shows the most recent verified training windows. Rollouts appear only after all 100 starts finish for a checkpoint.

| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 16,200 | 200 | 0.05869 | 1.045 | 0.0% | 1.09e-05 |
| Hybrid-1000 | 16,032 | 232 | 0.06526 | 1.078 | 0.0% | 1.17e-05 |
| SmolVLA-2000 | 16,032 | 232 | 0.06187 | 1.116 | 0.0% | 1.17e-05 |
| Hybrid-2000 | 16,100 | 200 | 0.06529 | 1.128 | 0.0% | 1.14e-05 |

The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.

- Seed 1000 has matching frame order, masks, flow noise and times through update 16,032.
- Seed 2000 has matching frame order, masks, flow noise and times through update 16,032.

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

## Hybrid minus SmolVLA on paired starts

| Seed / update | Hybrid only | SmolVLA only | Exact paired p | Peak difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1000/5000 | 3 | 5 | 0.7266 | -1.47 | [-8.90, +5.87] |
| 1000/10000 | 18 | 21 | 0.7493 | -0.53 | [-7.10, +6.24] |
| 1000/15000 | 22 | 20 | 0.8776 | -0.76 | [-6.27, +4.58] |
| 2000/5000 | 4 | 3 | 1 | +10.35 | [+2.80, +17.63] |
| 2000/10000 | 12 | 24 | 0.06525 | -9.77 | [-16.80, -3.01] |
| 2000/15000 | 25 | 19 | 0.4514 | -5.35 | [-12.05, +1.31] |

Both seeds reuse the same starts. Intervals describe starts within a training seed. Comparisons across checkpoints are exploratory.
