# PushT frozen-vision SFT · 20,000 updates

[Training design and verification](STUDY20.md)

![Training loss, gradient norms, success and coverage](study20.png)

This snapshot shows the most recent verified training windows. Rollouts appear only after all 100 starts finish for a checkpoint.

| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 4,450 | 200 | 0.23284 | 2.497 | 0.0% | 8.86e-05 |
| Hybrid-1000 | 5,000 | 200 | 0.22075 | 2.559 | 0.0% | 8.57e-05 |
| SmolVLA-2000 | 4,350 | 200 | 0.23693 | 2.805 | 0.0% | 8.91e-05 |
| Hybrid-2000 | 5,000 | 200 | 0.22083 | 2.445 | 0.0% | 8.57e-05 |

The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.

- Seed 1000 has matching frame order, masks, flow noise and times through update 4,450.
- Seed 2000 has matching frame order, masks, flow noise and times through update 4,350.
