# PushT Direct at epoch 10 · 16 steps and whole episodes

All six rows use the same per-epoch Direct evaluation with continuous inference and train-only BN calibration. Training order, batch sizes, counts, calibration indices and the 111 ordered cases match. These goal-image cases differ from the fixed-goal V3 benchmark.

| Training history | Backbone | Successes /111 | Success | Carry MSE | Improvement over persistence | Block error (px) |
|---|---|---:|---:|---:|---:|---:|
| 16 | Full | 18 | 16.2% | 0.05503 | 31.7% | 33.56 |
| 16 | RWKV | 12 | 10.8% | 0.05714 | 33.0% | 34.55 |
| 16 | Hybrid | 22 | 19.8% | 0.05496 | 34.3% | 35.25 |
| Whole | Full | 14 | 12.6% | 0.05504 | 32.2% | 33.49 |
| Whole | RWKV | 19 | 17.1% | 0.05715 | 32.3% | 35.24 |
| Whole | Hybrid | 13 | 11.7% | 0.05570 | 32.0% | 34.31 |

## Paired success differences

Gained and lost count matched cases that switched outcome for the first model relative to the second. Differences and pointwise 95% intervals use percentage points. The last row measures how the Hybrid advantage over RWKV changes with training history.

| First minus second | Gained | Lost | Difference | 95% interval |
|---|---:|---:|---:|---:|
| 16 · Hybrid − Full | 10 | 6 | +3.60 | [-2.70, +9.91] |
| 16 · Hybrid − RWKV | 13 | 3 | +9.01 | [+1.80, +17.12] |
| 16 · RWKV − Full | 7 | 13 | -5.41 | [-13.51, +2.70] |
| Whole · Hybrid − Full | 7 | 8 | -0.90 | [-9.01, +7.21] |
| Whole · Hybrid − RWKV | 4 | 10 | -5.41 | [-11.71, +0.90] |
| Whole · RWKV − Full | 12 | 7 | +4.50 | [-4.50, +13.51] |
| Hybrid − RWKV, 16 minus whole | — | — | +14.41 | [+5.41, +23.42] |

These exploratory comparisons use 5,000 shared bootstrap draws of 37 start families, keeping all three cases in a family together. Intervals omit training seed and GPU variation and have no multiple-comparison correction. Training used one seed on different devices. The whole-episode run shares the same dataset and contains up to 49 steps. Its separate final controller benchmark uses a different evaluation pass. This comparison uses the matched epoch-10 files throughout.
