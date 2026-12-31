# Interim PushT input ablation at 40k SFT

[Protocol and limitations](README.md) · [Original 40k study](../STUDY40.md)

Each condition covers 50 matched starts with each of two frozen policies. The five conditions contain 500 verified episodes, 142,137 commands and 18,006 decisions. Only complete batches shared by both fits and all five conditions enter these tables.

![Closed-loop success and running peak coverage](paths.png)

## Combined starts

Success requires overlap strictly above 95% in at most 300 actions. Peak is the mean of each episode’s maximum overlap after an action. Reach and stall columns count episodes. A stall requires at least 24 consecutive actions without block motion while overlap stays at or above 90%.

All changes compare the intervention with both paths enabled. Lost and gained refer to matched start and fit pairs. Paired 95% percentile intervals resample starts 20,000 times within each split and keep the two fits together. They describe start variation for these two fits.

| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both paths | 19/50 | 20/50 | 39/100 (39.00%) | reference | 81.11% | 65 | 18 |
| Reset history | 18/50 | 19/50 | 37/100 (37.00%) | -2.00 [-14.00, +10.00] | 79.73% | 64 | 21 |
| Mask world | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 9.40% | 0 | 0 |
| Mask direct vision | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 14.56% | 0 | 0 |
| Mask both | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 12.55% | 0 | 0 |

| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset history | 19 | 20 | 18 | 43 | -1.38 [-7.02, +4.16] |
| Mask world | 0 | 39 | 0 | 61 | -71.71 [-78.65, -63.90] |
| Mask direct vision | 0 | 39 | 0 | 61 | -66.55 [-74.54, -57.92] |
| Mask both | 0 | 39 | 0 | 61 | -68.57 [-76.01, -60.39] |

## What happened before the outcome

Exploratory diagnostics use saved simulator states. Movement means the block XY position ever exceeded one simulator unit of displacement from reset. Gain subtracts reset coverage from peak coverage. A command is outside if either XY component falls outside [0, 512]. Movement alone need not be purposeful, and the block can rotate in place.

| Condition | Block moved | Mean gain in pp | Outside commands |
| --- | ---: | ---: | ---: |
| Both paths | 99/100 (99.00%) | +72.59 | 0/25,953 (0.000%) |
| Reset history | 98/100 (98.00%) | +71.21 | 0/26,184 (0.000%) |
| Mask world | 21/100 (21.00%) | +0.88 | 1,375/30,000 (4.583%) |
| Mask direct vision | 73/100 (73.00%) | +6.04 | 0/30,000 (0.000%) |
| Mask both | 45/100 (45.00%) | +4.03 | 0/30,000 (0.000%) |

## Reserved starts 73000–73049

| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Both paths | 19/50 | 20/50 | 39/100 (39.00%) | reference | 81.11% | 65 | 18 |
| Reset history | 18/50 | 19/50 | 37/100 (37.00%) | -2.00 [-14.00, +10.00] | 79.73% | 64 | 21 |
| Mask world | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 9.40% | 0 | 0 |
| Mask direct vision | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 14.56% | 0 | 0 |
| Mask both | 0/50 | 0/50 | 0/100 (0.00%) | -39.00 [-50.00, -28.00] | 12.55% | 0 | 0 |

| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset history | 19 | 20 | 18 | 43 | -1.38 [-7.02, +4.16] |
| Mask world | 0 | 39 | 0 | 61 | -71.71 [-78.65, -63.90] |
| Mask direct vision | 0 | 39 | 0 | 61 | -66.55 [-74.54, -57.92] |
| Mask both | 0 | 39 | 0 | 61 | -68.57 [-76.01, -60.39] |

## Dependence on history

All 100 first plans match exactly between the full and history-reset policies. Executed commands, frames and physical state through the first decision interval agree. Of the 100 pairs that replan, 100 change at least one command during the second interval. The median across pairs of the mean command displacement is 9.89 simulator units. This comparison uses only the common executed portion of actions 9–16, with identical inputs at decision time apart from the stored history.

The reset changes success by -2.00 [-14.00, +10.00] percentage points. It loses 20 successes and gains 18. The effect on individual actions and the net change in success answer different questions.

Only a subset of the evaluation is available. The final comparison will include both sets of 100 starts and the first-decision swap check.

## Local controls

All 10 full-policy batches matched the archived 40k study starts and first noise draws. 0/10 first-plan hashes matched across machines. Every comparison here uses the local full-policy rerun on the same GPU as the masks. Checks covered model identity, packed episode data, the time-indexed noise stream, first commands, termination and a complete re-score from the saved trajectories.
