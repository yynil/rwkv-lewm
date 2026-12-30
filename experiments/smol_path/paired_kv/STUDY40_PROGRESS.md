# PushT · 20k to 40k continuation

[Protocol](STUDY40.md) · [Original 20k results](STUDY20_PROGRESS.md)

![Training, learning rate and simulator results](study40.png)

Training and evaluation are in progress. Each published score includes 100 completed episodes.

| Policy | Update | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 28,600 | 200 | 0.05621 | 1.112 | 0.0% | 1.355e-05 |
| Hybrid-1000 | 28,857 | 157 | 0.05677 | 1.143 | 0.0% | 1.32e-05 |
| SmolVLA-2000 | 28,500 | 200 | 0.05312 | 1.115 | 0.0% | 1.368e-05 |
| Hybrid-2000 | 28,900 | 200 | 0.05585 | 1.129 | 0.0% | 1.314e-05 |

The vertical line marks the continuation. Training curves show weighted windows of up to 200 updates. The dotted success reference is 42%.

All four runs reloaded the original AdamW moments and reproduced update 20,001 twice.

- Seed 1000 matches on samples, masks, noise and flow times through update 28,600.
- Seed 2000 matches on samples, masks, noise and flow times through update 28,500.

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

The reserved starts open after all four 40k evaluations on the original starts.

The 20k scores on original starts come from the completed study. Training seeds share the same 100 starts within each set. Paired intervals resample starts and keep both training seeds together. They condition on the two trained seeds.
