# PushT · Dense FPO with GAE and an independent critic

[Reward design](README.md) · [Offline audit](AUDIT.md) · [Terminal-only reference](../D_PROGRESS.md)

In progress. Verified 318/384 training batches and 1,200/2,000 clean evaluation episodes.

![Learning and matched closed-loop performance](dense.png)

## Training with exploration

Only the reward changes from the matching terminal-only run. Drep redraws the extra action noise. Each update uses 32 episodes, two optimizer passes and eight of 50 commands. Rates and timings cover the latest eight completed rounds per fit. Curves show trailing eight-round averages above and fixed-start evaluations below.

| Fit | Rounds | Episodes | Success | Peak | Conversion | Feedback | Brier | ECE | Seconds per round¹ | Reload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 79 | 2,528 | 29.7% | 78.14% | 76/154 (49.4%) | 51.2% | 0.1698 | 7.26% | 100.9 | yes |
| Drep-1000 | 79 | 2,528 | 23.0% | 76.81% | 59/144 (41.0%) | 47.8% | 0.1411 | 5.44% | 101.0 | yes |
| D-2000 | 80 | 2,560 | 27.0% | 79.91% | 69/160 (43.1%) | 48.5% | 0.1589 | 6.88% | 100.9 | yes |
| Drep-2000 | 80 | 2,560 | 39.1% | 84.80% | 100/186 (53.8%) | 53.9% | 0.2134 | 8.95% | 100.3 | yes |

¹ Includes simulation, replay, archiving and updates. Excludes checkpointing and clean evaluation. Conversion counts successful episodes among those reaching 90% coverage. Feedback counts absolute process rewards above 0.001 outside terminal intervals. Brier and calibration error use decision-weighted pre-update predictions in success units.

## Reward checks across all completed rounds

| Fit | False wins | Rewarded worse poses | Paid retreats after 90% | Flat intervals after 90% | Largest return residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| D-1000 | 0 | 0 | 0/1210 | 3336/5155 | 2.22e-16 |
| Drep-1000 | 0 | 0 | 0/1143 | 3681/5476 | 2.22e-16 |
| D-2000 | 0 | 0 | 0/1221 | 3372/5197 | 3.33e-16 |
| Drep-2000 | 0 | 0 | 0/1251 | 3086/4961 | 2.22e-16 |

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
| 48 | D-1000 | 38/100 | 83.07% | 38/67 (56.7%) | 20 | 26 | 18 | +0 pp | -8 pp |
| 48 | Drep-1000 | 41/100 | 81.26% | 41/70 (58.6%) | 18 | 28 | 23 | -2 pp | -5 pp |
| 48 | D-2000 | 38/100 | 79.04% | 38/63 (60.3%) | 19 | 25 | 19 | +0 pp | -6 pp |
| 48 | Drep-2000 | 44/100 | 79.92% | 44/71 (62.0%) | 25 | 19 | 19 | +4 pp | +0 pp |
| 72 | D-1000 | 30/100 | 79.65% | 30/65 (46.2%) | 18 | 28 | 12 | -5 pp | -16 pp |
| 72 | Drep-1000 | 29/100 | 79.68% | 29/59 (49.2%) | 14 | 32 | 15 | -2 pp | -17 pp |
| 72 | D-2000 | 38/100 | 78.25% | 38/60 (63.3%) | 23 | 21 | 15 | -5 pp | -6 pp |
| 72 | Drep-2000 | 29/100 | 76.00% | 29/57 (50.9%) | 18 | 26 | 11 | -2 pp | -15 pp |

| Round | Paired comparison | Success change in pp [95%] | Peak change in pp [95%] |
| ---: | --- | ---: | ---: |
| 24 | Dense D vs terminal D | -0.50 [-9.00, +8.00] | +1.26 [-1.90, +4.46] |
| 24 | Dense D vs SFT | -1.00 [-9.50, +8.00] | +2.75 [-0.63, +6.28] |
| 24 | Dense Drep vs terminal Drep | -4.00 [-13.00, +5.50] | -4.67 [-8.57, -0.82] |
| 24 | Dense Drep vs SFT | -6.00 [-15.00, +3.00] | -1.98 [-5.81, +1.77] |
| 48 | Dense D vs terminal D | +0.00 [-9.00, +9.50] | -1.89 [-4.75, +0.89] |
| 48 | Dense D vs SFT | -7.00 [-16.00, +2.00] | -0.05 [-3.70, +3.69] |
| 48 | Dense Drep vs terminal Drep | +1.00 [-8.00, +9.50] | -2.52 [-6.10, +1.11] |
| 48 | Dense Drep vs SFT | -2.50 [-11.50, +7.00] | -0.52 [-4.10, +3.09] |
| 72 | Dense D vs terminal D | -5.00 [-13.00, +3.00] | -1.85 [-5.63, +1.98] |
| 72 | Dense D vs SFT | -11.00 [-19.50, -2.50] | -2.16 [-6.34, +2.16] |
| 72 | Dense Drep vs terminal Drep | -2.00 [-10.50, +6.50] | -4.23 [-7.99, -0.53] |
| 72 | Dense Drep vs SFT | -16.00 [-25.00, -7.50] | -3.27 [-6.77, +0.27] |

## Reserved starts

No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.

| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | 45/73 (61.6%) | – | – | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | 42/65 (64.6%) | – | – | – | – | – |

Pending the first complete evaluation.

The primary comparison pairs D with its terminal-only counterpart at round 96 on the reserved starts. The same reserved starts were used to test SFT and the terminal-only policies. Drep is a separate sensitivity check. Intervals resample 100 matched starts 20,000 times while keeping the two seeds together. These intervals describe variation across starts for these fits.
