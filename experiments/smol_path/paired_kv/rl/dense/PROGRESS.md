# PushT · Dense FPO with GAE and an independent critic

[Reward design](README.md) · [Offline audit](AUDIT.md) · [Terminal-only reference](../D_PROGRESS.md)

In progress. Verified 10/384 training batches and 0/2,000 clean evaluation episodes.

![Learning and matched closed-loop performance](dense.png)

## Training with exploration

Only the reward changes from the matching terminal-only run. Drep redraws the extra action noise. Each update uses 32 episodes, two optimizer passes and eight of 50 commands. Rates and timings cover the latest eight completed rounds per fit. Curves show trailing eight-round averages above and fixed-start evaluations below.

| Fit | Rounds | Episodes | Success | Peak | Conversion | Feedback | Brier | ECE | Seconds per round¹ | Reload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D-1000 | 2 | 64 | 34.4% | 76.39% | 22/39 (56.4%) | 55.0% | 0.1953 | 9.99% | 103.3 | yes |
| Drep-1000 | 2 | 64 | 23.4% | 74.88% | 15/37 (40.5%) | 54.6% | 0.1586 | 9.08% | 104.4 | yes |
| D-2000 | 3 | 96 | 42.7% | 83.01% | 41/70 (58.6%) | 57.8% | 0.2183 | 9.53% | 99.4 | yes |
| Drep-2000 | 3 | 96 | 44.8% | 84.25% | 43/71 (60.6%) | 59.7% | 0.2382 | 11.82% | 100.3 | yes |

¹ Includes simulation, replay, archiving and updates. Excludes checkpointing and clean evaluation. Conversion counts successful episodes among those reaching 90% coverage. Feedback counts absolute process rewards above 0.001 outside terminal intervals. Brier and calibration error use decision-weighted pre-update predictions in success units.

## Reward checks across all completed rounds

| Fit | False wins | Rewarded worse poses | Paid retreats after 90% | Flat intervals after 90% | Largest return residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| D-1000 | 0 | 0 | 0/25 | 43/80 | 1.11e-16 |
| Drep-1000 | 0 | 0 | 0/34 | 67/113 | 1.11e-16 |
| D-2000 | 0 | 0 | 0/54 | 99/182 | 2.22e-16 |
| Drep-2000 | 0 | 0 | 0/49 | 129/203 | 2.22e-16 |

A false win is a disagreement between the sign of total return and simulator success. A worse pose loses over 0.1 coverage point while neither position nor angle improves. The retreat and flat counts only cover nonterminal decision intervals. Paid retreats lose over 0.1 point from at least 90% coverage and still collect positive credit. Flat intervals have unchanged endpoint coverage within 1e−10. The balance check compares total reward plus reset potential against true success. Zero violations cannot rule out every learned shortcut.

## Fixed starts

No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.

| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 46/100 | 81.65% | 46/71 (64.8%) | – | – | – | – | – |
| 0 | SFT-2000 | 44/100 | 80.57% | 44/68 (64.7%) | – | – | – | – | – |

Pending the first complete evaluation.

## Reserved starts

No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.

| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | 45/100 | 82.55% | 45/73 (61.6%) | – | – | – | – | – |
| 0 | SFT-2000 | 42/100 | 79.50% | 42/65 (64.6%) | – | – | – | – | – |

Pending the first complete evaluation.

The primary comparison pairs D with its terminal-only counterpart at round 96 on the reserved starts. The same reserved starts were used to test SFT and the terminal-only policies. Drep is a separate sensitivity check. Intervals resample 100 matched starts 20,000 times while keeping the two seeds together. These intervals describe variation across starts for these fits.
