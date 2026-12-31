# Complete PushT input ablation at 40k SFT

[Protocol and limitations](README.md) · [Original 40k study](../STUDY40.md)

Each condition covers 200 matched starts with each of two frozen policies. The five conditions contain 2,000 verified episodes, 570,986 commands and 72,340 decisions. Only complete batches shared by both fits and all five conditions enter these tables.

![Closed-loop success and running peak coverage](paths.png)

## Combined starts

Success requires overlap strictly above 95% in at most 300 actions. Peak is the mean of each episode’s maximum overlap after an action. Reach and stall columns count episodes. A stall requires at least 24 consecutive actions without block motion while overlap stays at or above 90%.

All changes compare the intervention with both paths enabled. Lost and gained refer to matched start and fit pairs. Paired 95% percentile intervals resample starts 20,000 times within each split and keep the two fits together. They describe start variation for these two fits.

| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both paths | 85/200 | 77/200 | 162/400 (40.50%) | reference | 81.84% | 274 | 71 |
| Reset history | 67/200 | 63/200 | 130/400 (32.50%) | -8.00 [-14.00, -2.00] | 78.56% | 255 | 90 |
| Mask world | 0/200 | 0/200 | 0/400 (0.00%) | -40.50 [-45.50, -35.50] | 8.32% | 0 | 0 |
| Mask direct vision | 0/200 | 0/200 | 0/400 (0.00%) | -40.50 [-45.50, -35.50] | 11.58% | 0 | 0 |
| Mask both | 0/200 | 0/200 | 0/400 (0.00%) | -40.50 [-45.50, -35.50] | 10.19% | 0 | 0 |

| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset history | 64 | 98 | 66 | 172 | -3.28 [-6.35, -0.27] |
| Mask world | 0 | 162 | 0 | 238 | -73.52 [-76.91, -70.00] |
| Mask direct vision | 0 | 162 | 0 | 238 | -70.26 [-73.89, -66.52] |
| Mask both | 0 | 162 | 0 | 238 | -71.65 [-75.20, -68.00] |

## What happened before the outcome

Exploratory diagnostics use saved simulator states. Movement means the block XY position ever exceeded one simulator unit of displacement from reset. Gain subtracts reset coverage from peak coverage. A command is outside if either XY component falls outside [0, 512]. Movement alone need not be purposeful, and the block can rotate in place.

| Condition | Block moved | Mean gain in pp | Outside commands |
| --- | ---: | ---: | ---: |
| Both paths | 399/400 (99.75%) | +75.02 | 0/103,279 (0.000%) |
| Reset history | 397/400 (99.25%) | +71.74 | 0/107,707 (0.000%) |
| Mask world | 115/400 (28.75%) | +1.50 | 5,825/120,000 (4.854%) |
| Mask direct vision | 284/400 (71.00%) | +4.76 | 0/120,000 (0.000%) |
| Mask both | 191/400 (47.75%) | +3.37 | 0/120,000 (0.000%) |

## Reserved starts 73000–73099

| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both paths | 38/100 | 38/100 | 76/200 (38.00%) | reference | 80.83% | 132 | 37 |
| Reset history | 31/100 | 38/100 | 69/200 (34.50%) | -3.50 [-12.00, +5.00] | 78.18% | 122 | 37 |
| Mask world | 0/100 | 0/100 | 0/200 (0.00%) | -38.00 [-45.50, -30.50] | 9.72% | 0 | 0 |
| Mask direct vision | 0/100 | 0/100 | 0/200 (0.00%) | -38.00 [-45.50, -30.50] | 13.39% | 0 | 0 |
| Mask both | 0/100 | 0/100 | 0/200 (0.00%) | -38.00 [-45.50, -30.50] | 12.15% | 0 | 0 |

| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset history | 33 | 43 | 36 | 88 | -2.66 [-6.79, +1.34] |
| Mask world | 0 | 76 | 0 | 124 | -71.11 [-76.12, -65.93] |
| Mask direct vision | 0 | 76 | 0 | 124 | -67.44 [-72.88, -61.80] |
| Mask both | 0 | 76 | 0 | 124 | -68.68 [-74.03, -63.20] |

## Original starts 1000–1099

| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both paths | 47/100 | 39/100 | 86/200 (43.00%) | reference | 82.84% | 142 | 34 |
| Reset history | 36/100 | 25/100 | 61/200 (30.50%) | -12.50 [-21.00, -4.00] | 78.95% | 133 | 53 |
| Mask world | 0/100 | 0/100 | 0/200 (0.00%) | -43.00 [-49.50, -36.50] | 6.92% | 0 | 0 |
| Mask direct vision | 0/100 | 0/100 | 0/200 (0.00%) | -43.00 [-49.50, -36.50] | 9.77% | 0 | 0 |
| Mask both | 0/100 | 0/100 | 0/200 (0.00%) | -43.00 [-49.50, -36.50] | 8.23% | 0 | 0 |

| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset history | 31 | 55 | 30 | 84 | -3.90 [-8.47, +0.50] |
| Mask world | 0 | 86 | 0 | 114 | -75.92 [-80.45, -71.14] |
| Mask direct vision | 0 | 86 | 0 | 114 | -73.07 [-77.82, -68.05] |
| Mask both | 0 | 86 | 0 | 114 | -74.62 [-79.23, -69.67] |

## Dependence on history

All 400 first plans match exactly between the full and history-reset policies. Executed commands, frames and physical state through the first decision interval agree. Of the 400 pairs that replan, 400 change at least one command during the second interval. The median across pairs of the mean command displacement is 10.09 simulator units. This comparison uses only the common executed portion of actions 9–16, with identical inputs at decision time apart from the stored history.

The reset changes success by -8.00 [-14.00, -2.00] percentage points. It loses 98 successes and gains 66. The effect on individual actions and the net change in success answer different questions.

## First-decision content swaps

Each test replaces one input with the preceding scene’s real features in a circular batch of ten. The other input, task, robot position and flow noise stay fixed. The unmodified eager policy reproduced every archived first plan. Distances are mean Euclidean changes over the first eight planned XY commands in the 512-unit workspace.

| Swapped features | Plans changed | Median | 25th–75th percentile |
| --- | ---: | ---: | ---: |
| World readout | 400/400 | 67.76 | 41.23–99.13 |
| Direct connector | 400/400 | 40.02 | 25.98–62.20 |

These probes measure immediate sensitivity. The inputs can describe inconsistent scenes, so the distances do not assign a fraction of task success to either source.

## Local controls

All 40 full-policy batches matched the archived 40k study starts and first noise draws. 0/40 first-plan hashes matched across machines. Every comparison here uses the local full-policy rerun on the same GPU as the masks. Checks covered model identity, packed episode data, the time-indexed noise stream, first commands, termination and a complete re-score from the saved trajectories.

## Replaying the clean SFT control on another device

The 4090 reference uses the archived fixed-period SFT evaluation from the [cadence study](../rl/dense/ablation/README.md). Weight hashes, starts, and the full flow noise banks agree. The differences below compare unmasked policies across runs. They are separate from the within-device interventions.

| Starts | Archived 4090 | Local 3090 Ti | Changed outcomes |
| --- | ---: | ---: | ---: |
| 73000–73099 | 87/200 | 76/200 | 85/200 |
| 1000–1099 | 90/200 | 86/200 | 82/200 |

The median mean shift over the first eight XY commands is 0.524 workspace units (25th–75th percentile 0.340–0.819). Small early differences can lead to distinct feedback trajectories. This check does not isolate their numerical cause.
