# PushT · Dense FPO with GAE and an independent critic

[Reward design](README.md) · [Offline audit](AUDIT.md) · [Terminal-only reference](../D_PROGRESS.md)

In progress. Verified 152/384 training batches and 400/2,000 clean evaluation episodes.

![Learning and matched closed-loop performance](dense.png)

## Training with exploration

Only the reward changes from the matching terminal-only run. Drep redraws the extra action noise. Each update uses 32 episodes, two optimizer passes and eight of 50 commands. Rates and timings cover the latest eight completed rounds per fit. Curves show trailing eight-round averages above and fixed-start evaluations below.

| Fit | Rounds | Episodes | Success | Peak | Conversion | Feedback | Brier | ECE | Seconds per round¹ | Reload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 38 | 1,216 | 39.1% | 77.16% | 100/174 (57.5%) | 48.1% | 0.2133 | 6.56% | 101.7 | yes |
| Drep-1000 | 37 | 1,184 | 37.9% | 76.62% | 97/173 (56.1%) | 49.3% | 0.2071 | 11.07% | 100.3 | yes |
| D-2000 | 39 | 1,248 | 34.4% | 81.99% | 88/178 (49.4%) | 54.9% | 0.2188 | 15.98% | 100.7 | yes |
| Drep-2000 | 38 | 1,216 | 41.0% | 83.73% | 105/185 (56.8%) | 55.1% | 0.2337 | 9.58% | 100.3 | yes |

¹ Includes simulation, replay, archiving and updates. Excludes checkpointing and clean evaluation. Conversion counts successful episodes among those reaching 90% coverage. Feedback counts absolute process rewards above 0.001 outside terminal intervals. Brier and calibration error use decision-weighted pre-update predictions in success units.

## Reward checks across all completed rounds

| Fit | False wins | Rewarded worse poses | Paid retreats after 90% | Flat intervals after 90% | Largest return residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| D-1000 | 0 | 0 | 0/604 | 1583/2474 | 2.22e-16 |
| Drep-1000 | 0 | 0 | 0/542 | 1414/2231 | 2.22e-16 |
| D-2000 | 0 | 0 | 0/671 | 1446/2411 | 3.33e-16 |
| Drep-2000 | 0 | 0 | 0/642 | 1509/2469 | 2.22e-16 |

A false win is a disagreement between the sign of total return and simulator success. A worse pose loses over 0.1 coverage point while neither position nor angle improves. The retreat and flat counts only cover nonterminal decision intervals. Paid retreats lose over 0.1 point from at least 90% coverage and still collect positive credit. Flat intervals have unchanged endpoint coverage within 1e−10. The balance check compares total reward plus reset potential against true success. Zero violations cannot rule out every learned shortcut.

## Fixed starts

No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.

| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | 46/71 (64.8%) | – | – | – | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | 44/68 (64.7%) | – | – | – | – | – |
| 24 | D-1000 | 38/100 | 85.63% | 38/79 (48.1%) | 19 | 27 | 19 | -7 pp | -8 pp |
| 24 | Drep-1000 | 42/100 | 81.03% | 42/68 (61.8%) | 24 | 22 | 18 | +2 pp | -4 pp |
| 24 | D-2000 | 50/100 | 82.09% | 50/74 (67.6%) | 25 | 19 | 25 | +6 pp | +6 pp |
| 24 | Drep-2000 | 36/100 | 77.24% | 36/64 (56.2%) | 16 | 28 | 20 | -10 pp | -8 pp |

| Round | Paired comparison | Success change in pp [95%] | Peak change in pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | Dense D vs terminal D | -0.50 [-9.00, +8.00] | +1.26 [-1.90, +4.46] |
| 24 | Dense D vs SFT | -1.00 [-9.50, +8.00] | +2.75 [-0.63, +6.28] |
| 24 | Dense Drep vs terminal Drep | -4.00 [-13.00, +5.50] | -4.67 [-8.57, -0.82] |
| 24 | Dense Drep vs SFT | -6.00 [-15.00, +3.00] | -1.98 [-5.81, +1.77] |

## Reserved starts

No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.

| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | 45/73 (61.6%) | – | – | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | 42/65 (64.6%) | – | – | – | – | – |

Pending the first complete evaluation.

The primary comparison pairs D with its terminal-only counterpart at round 96 on the reserved starts. The same reserved starts were used to test SFT and the terminal-only policies. Drep is a separate sensitivity check. Intervals resample 100 matched starts 20,000 times while keeping the two seeds together. These intervals describe variation across starts for these fits.
