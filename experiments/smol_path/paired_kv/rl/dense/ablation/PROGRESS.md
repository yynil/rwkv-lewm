# PushT control and credit ablations

[Protocol](README.md) · [Dense control](../PROGRESS.md) · [Near-goal diagnosis](../near_goal/README.md)

Verified 0/768 new training batches and 2800/8800 clean evaluation episodes.

In progress.

![Matched fixed-start results](ablation.png)

## Clean closed loop

Success requires a first hit strictly above 95%. Conversion divides wins by starts reaching 90%. Long stalls count episodes with 24 consecutive stationary actions at or above 90%, among episodes first reaching 90% with at least 24 actions left. Slips count any subsequent dip below 90%. Calls are per episode.

### Fixed starts

| Round | Actor | Condition | Wins | Peak | Conversion | Long stalls | Slips | Calls |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | SFT-1000 | Fixed 8 | 46/100 | 81.65% | 46/71 (64.8%) | 19/64 (29.7%) | 32/71 (45.1%) | 32.2 |
| 0 | SFT-1000 | Adaptive | 43/100 | 81.50% | 43/70 (61.4%) | 20/66 (30.3%) | 30/70 (42.9%) | 33.8 |
| 0 | SFT-2000 | Fixed 8 | 44/100 | 80.57% | 44/68 (64.7%) | 17/63 (27.0%) | 35/68 (51.5%) | 32.3 |
| 0 | SFT-2000 | Adaptive | 47/100 | 80.54% | 47/66 (71.2%) | 20/60 (33.3%) | 26/66 (39.4%) | 33.6 |
| 24 | D-1000 | Fixed 8 · λ 0.95 | 38/100 | 85.63% | 38/79 (48.1%) | 23/76 (30.3%) | 50/79 (63.3%) | 32.8 |
| 24 | D-1000 | Adaptive · λ 0.95 | 43/100 | 85.94% | 43/78 (55.1%) | 31/74 (41.9%) | 39/78 (50.0%) | 35.1 |
| 24 | D-2000 | Fixed 8 · λ 0.95 | 50/100 | 82.09% | 50/74 (67.6%) | 17/71 (23.9%) | 35/74 (47.3%) | 32.1 |
| 24 | D-2000 | Adaptive · λ 0.95 | 51/100 | 82.01% | 51/75 (68.0%) | 23/69 (33.3%) | 27/75 (36.0%) | 34.1 |
| 24 | Drep-1000 | Fixed 8 · λ 0.95 | 42/100 | 81.03% | 42/68 (61.8%) | 19/66 (28.8%) | 35/68 (51.5%) | 32.0 |
| 24 | Drep-1000 | Adaptive · λ 0.95 | 46/100 | 81.41% | 46/72 (63.9%) | 25/68 (36.8%) | 30/72 (41.7%) | 33.7 |
| 24 | Drep-2000 | Fixed 8 · λ 0.95 | 36/100 | 77.24% | 36/64 (56.2%) | 14/63 (22.2%) | 39/64 (60.9%) | 33.0 |
| 24 | Drep-2000 | Adaptive · λ 0.95 | 41/100 | 77.49% | 41/65 (63.1%) | 21/64 (32.8%) | 28/65 (43.1%) | 34.1 |
| 48 | D-1000 | Fixed 8 · λ 0.95 | 38/100 | 83.07% | 38/67 (56.7%) | 23/64 (35.9%) | 36/67 (53.7%) | 33.2 |
| 48 | D-1000 | Adaptive · λ 0.95 | 38/100 | 82.97% | 38/65 (58.5%) | 29/64 (45.3%) | 25/65 (38.5%) | 34.8 |
| 48 | D-2000 | Fixed 8 · λ 0.95 | 38/100 | 79.04% | 38/63 (60.3%) | 16/59 (27.1%) | 26/63 (41.3%) | 33.2 |
| 48 | D-2000 | Adaptive · λ 0.95 | 37/100 | 79.12% | 37/63 (58.7%) | 32/58 (55.2%) | 20/63 (31.7%) | 35.8 |
| 48 | Drep-1000 | Fixed 8 · λ 0.95 | 41/100 | 81.26% | 41/70 (58.6%) | 20/66 (30.3%) | 32/70 (45.7%) | 32.4 |
| 48 | Drep-1000 | Adaptive · λ 0.95 | 37/100 | 81.14% | 37/65 (56.9%) | 30/63 (47.6%) | 31/65 (47.7%) | 36.0 |
| 48 | Drep-2000 | Fixed 8 · λ 0.95 | 44/100 | 79.92% | 44/71 (62.0%) | 15/67 (22.4%) | 35/71 (49.3%) | 32.2 |
| 48 | Drep-2000 | Adaptive · λ 0.95 | 43/100 | 79.54% | 43/66 (65.2%) | 25/60 (41.7%) | 28/66 (42.4%) | 34.7 |
| 72 | D-1000 | Fixed 8 · λ 0.95 | 30/100 | 79.65% | 30/65 (46.2%) | 29/63 (46.0%) | 32/65 (49.2%) | 33.7 |
| 72 | D-2000 | Fixed 8 · λ 0.95 | 38/100 | 78.25% | 38/60 (63.3%) | 16/57 (28.1%) | 26/60 (43.3%) | 33.0 |
| 72 | Drep-1000 | Fixed 8 · λ 0.95 | 29/100 | 79.68% | 29/59 (49.2%) | 20/50 (40.0%) | 23/59 (39.0%) | 35.3 |
| 72 | Drep-2000 | Fixed 8 · λ 0.95 | 29/100 | 76.00% | 29/57 (50.9%) | 16/53 (30.2%) | 36/57 (63.2%) | 35.0 |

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
| eval | D | 24 | Adaptive · λ 0.95 | +3.0 [-5.0, +10.5] | 33 | 27 | +5.5 (145) | +8.8 (136) |
| eval | D | 48 | Adaptive · λ 0.95 | -0.5 [-7.5, +6.5] | 22 | 23 | -4.2 (118) | +18.8 (112) |
| eval | Drep | 24 | Adaptive · λ 0.95 | +4.5 [-1.5, +10.5] | 28 | 19 | +7.1 (127) | +9.0 (122) |
| eval | Drep | 48 | Adaptive · λ 0.95 | -2.5 [-9.5, +4.5] | 23 | 28 | +0.8 (129) | +20.2 (119) |
