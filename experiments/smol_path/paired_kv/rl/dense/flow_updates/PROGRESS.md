# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 108/1152 new training batches and 300/6000 clean evaluation episodes.

![Matched fixed-start evaluations](flows.png)

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 24 | 105/256 (41.0%) | 105/186 (56.5%) | 52/180 (28.9%) | 84.9 | 22.8 | 0.3488 | 105/100 | 100.0% | — | 0 |
| D-1000 | Original | 24 | 100/256 (39.1%) | 100/190 (52.6%) | 39/177 (22.0%) | 78.1 | 22.5 | — | — | 100.0% | 0.00% | 0 |
| Drep-1000 | B • Success | 25 | 99/256 (38.7%) | 99/180 (55.0%) | 47/169 (27.8%) | 85.1 | 23.0 | 0.3511 | 99/102 | 100.0% | — | 0 |
| Drep-1000 | Original | 25 | 102/256 (39.8%) | 102/177 (57.6%) | 49/169 (29.0%) | 77.6 | 22.1 | — | — | 100.0% | 0.00% | 0 |
| D-2000 | B • Success | 31 | 110/256 (43.0%) | 110/187 (58.8%) | 50/179 (27.9%) | 82.3 | 22.5 | 0.3488 | 110/115 | 100.0% | — | 0 |
| D-2000 | Original | 31 | 115/256 (44.9%) | 115/197 (58.4%) | 55/188 (29.3%) | 76.2 | 22.0 | — | — | 100.0% | 0.00% | 0 |
| Drep-2000 | B • Success | 28 | 105/256 (41.0%) | 105/176 (59.7%) | 50/168 (29.8%) | 83.1 | 22.8 | 0.3594 | 105/100 | 100.0% | — | 0 |
| Drep-2000 | Original | 28 | 100/256 (39.1%) | 100/183 (54.6%) | 46/172 (26.7%) | 78.2 | 22.5 | — | — | 100.0% | 0.00% | 0 |

## Closed loop without extra action jitter

Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.

Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.

### Fixed starts · round 24

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 42 | 36 |
| Drep | B • Success | 32 | 44 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 78/200 (39.0%) | 79.13% | 78/132 (59.1%) | 33/129 (25.6%) | 74 | 40 | 50 | 38 |
| Drep | B • Success | 76/200 (38.0%) | 81.09% | 76/136 (55.9%) | 44/126 (34.9%) | 80 | 42 | 48 | 34 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| Drep | B vs SFT | -7.0 [-16.0, +2.0] | -16.2 [-29.2, -2.8] | 105 | +15.8 [+1.2, +29.8] | 95 |
