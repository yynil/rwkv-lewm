# PushT · 20k to 40k continuation

[Protocol](STUDY40.md) · [Original 20k results](STUDY20_PROGRESS.md)

![Training, learning rate and simulator results](study40.png)

Training and evaluation are in progress. Each published score includes 100 completed episodes.

| Policy | Update | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 21,643 | 193 | 0.05969 | 1.189 | 0.0% | 1.985e-05 |
| Hybrid-1000 | 22,444 | 194 | 0.06549 | 1.236 | 0.0% | 1.957e-05 |
| SmolVLA-2000 | 21,643 | 193 | 0.05947 | 1.182 | 0.0% | 1.985e-05 |
| Hybrid-2000 | 22,444 | 194 | 0.06328 | 1.169 | 0.0% | 1.957e-05 |

The vertical line marks the continuation. Training curves show weighted windows of up to 200 updates. The dotted success reference is 42%.

All four runs reloaded the original AdamW moments and reproduced update 20,001 twice.

- Seed 1000 matches on samples, masks, noise and flow times through update 21,643.
- Seed 2000 matches on samples, masks, noise and flow times through update 21,643.

## Original starts · 1000–1099

| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |
| ---: | --- | ---: | ---: | ---: |
| 20,000 | SmolVLA-1000 | 39/100 | 30.0%–48.8% | 84.14% |
| 20,000 | Hybrid-1000 | 42/100 | 32.8%–51.8% | 80.36% |
| 20,000 | SmolVLA-2000 | 38/100 | 29.1%–47.8% | 82.94% |
| 20,000 | Hybrid-2000 | 40/100 | 30.9%–49.8% | 78.47% |

The reserved starts open after all four 40k evaluations on the original starts.

The 20k scores on original starts come from the completed study. Training seeds share the same 100 starts within each set. Paired intervals resample starts and keep both training seeds together. They condition on the two trained seeds.
