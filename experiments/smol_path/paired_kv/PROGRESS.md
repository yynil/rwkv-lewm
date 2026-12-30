# Paired PushT results

Verified 5 of 25 epochs and 250 updates per model. Each update uses the same 512 examples, validity masks, noise and flow times in both arms.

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
