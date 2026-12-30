# PushT frozen-vision SFT · 20,000 updates

[Training design and verification](STUDY20.md)

![Training loss, gradient norms, success and coverage](study20.png)

This snapshot shows the most recent verified training windows. Rollouts appear only after all 100 starts finish for a checkpoint.

| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 9,350 | 200 | 0.11209 | 1.801 | 0.0% | 5.62e-05 |
| Hybrid-1000 | 10,000 | 200 | 0.10374 | 1.691 | 0.0% | 5.13e-05 |
| SmolVLA-2000 | 9,200 | 200 | 0.10982 | 1.853 | 0.0% | 5.74e-05 |
| Hybrid-2000 | 10,000 | 200 | 0.10670 | 1.559 | 0.0% | 5.13e-05 |

The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.

- Seed 1000 has matching frame order, masks, flow noise and times through update 9,350.
- Seed 2000 has matching frame order, masks, flow noise and times through update 9,200.

## Fixed-start closed loop

| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |
| ---: | --- | ---: | ---: | ---: |
| 5,000 | SmolVLA-1000 | 5/100 | 2.2%–11.2% | 57.81% |
| 5,000 | Hybrid-1000 | 3/100 | 1.0%–8.5% | 56.34% |
| 5,000 | SmolVLA-2000 | 3/100 | 1.0%–8.5% | 45.76% |
| 5,000 | Hybrid-2000 | 4/100 | 1.6%–9.8% | 56.11% |

## Hybrid minus SmolVLA on paired starts

| Seed / update | Hybrid only | SmolVLA only | Exact paired p | Peak difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1000/5000 | 3 | 5 | 0.7266 | -1.47 | [-8.90, +5.87] |
| 2000/5000 | 4 | 3 | 1 | +10.35 | [+2.80, +17.63] |

Both seeds reuse the same starts. Intervals describe starts within a training seed. Comparisons across checkpoints are exploratory.
