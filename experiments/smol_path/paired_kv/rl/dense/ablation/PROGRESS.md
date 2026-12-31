# PushT control and credit ablations

[Protocol](README.md) · [Dense control](../PROGRESS.md) · [Near-goal diagnosis](../near_goal/README.md)

Verified 0/768 new training batches and 800/8800 clean evaluation episodes.

In progress.

## Clean closed loop

Success requires a first hit strictly above 95%. Conversion divides wins by starts reaching 90%. Long stalls count episodes with 24 consecutive stationary actions at or above 90%, among episodes first reaching 90% with at least 24 actions left. Slips count any subsequent dip below 90%. Calls are per episode.

### Fixed starts

| Round | Actor | Condition | Wins | Peak | Conversion | Long stalls | Slips | Calls |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | Fixed 8 | 46/100 | 81.65% | 46/71 (64.8%) | 19/64 (29.7%) | 32/71 (45.1%) | 32.2 |
| 0 | SFT-1000 | Adaptive | 43/100 | 81.50% | 43/70 (61.4%) | 20/66 (30.3%) | 30/70 (42.9%) | 33.8 |
| 0 | SFT-2000 | Fixed 8 | 44/100 | 80.57% | 44/68 (64.7%) | 17/63 (27.0%) | 35/68 (51.5%) | 32.3 |
| 0 | SFT-2000 | Adaptive | 47/100 | 80.54% | 47/66 (71.2%) | 20/60 (33.3%) | 26/66 (39.4%) | 33.6 |

### Reserved starts

| Round | Actor | Condition | Wins | Peak | Conversion | Long stalls | Slips | Calls |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | Fixed 8 | 45/100 | 82.55% | 45/73 (61.6%) | 19/71 (26.8%) | 44/73 (60.3%) | 32.4 |
| 0 | SFT-1000 | Adaptive | 52/100 | 83.11% | 52/75 (69.3%) | 27/70 (38.6%) | 33/75 (44.0%) | 34.0 |
| 0 | SFT-2000 | Fixed 8 | 42/100 | 79.50% | 42/65 (64.6%) | 16/59 (27.1%) | 38/65 (58.5%) | 33.5 |
| 0 | SFT-2000 | Adaptive | 38/100 | 79.30% | 38/63 (60.3%) | 18/59 (30.5%) | 32/63 (50.8%) | 35.7 |

## Paired differences

Each comparison subtracts the fixed 8-step control at the same round and seeds. SFT has no λ. Other controls use 0.95. Differences are percentage points. The success interval resamples the 100 scene indices 20,000 times, retaining both seeds. The last two columns use common eligible episodes only, with denominators in parentheses. These conditional populations depend on the policies.

| Split | Fit | Round | Variant | Δ success [95%] | New | Lost | Δ conversion | Δ long stalls |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| eval | SFT | 0 | Adaptive | +0.0 [-7.5, +7.5] | 27 | 27 | -1.5 (131) | +5.0 (119) |
| new | SFT | 0 | Adaptive | +1.5 [-5.0, +8.0] | 29 | 26 | +1.5 (131) | +8.2 (122) |
