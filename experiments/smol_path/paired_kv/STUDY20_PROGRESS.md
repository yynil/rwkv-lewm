# PushT frozen-vision SFT · 20,000 updates

[Training design and verification](STUDY20.md)

![Training loss, gradient norms, success and coverage](study20.png)

This snapshot shows the most recent verified training windows. Rollouts appear only after all 100 starts finish for a checkpoint.

| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLA-1000 | 1,000 | 200 | 0.47541 | 5.126 | 3.0% | 9.99e-05 |
| Hybrid-1000 | 1,150 | 200 | 0.46067 | 4.828 | 3.0% | 9.92e-05 |
| SmolVLA-2000 | 1,000 | 200 | 0.47949 | 5.336 | 4.5% | 9.99e-05 |
| Hybrid-2000 | 1,350 | 200 | 0.43834 | 4.491 | 1.5% | 9.89e-05 |

The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.

- Seed 1000 has matching frame order, masks, flow noise and times through update 1,000.
- Seed 2000 has matching frame order, masks, flow noise and times through update 1,000.
