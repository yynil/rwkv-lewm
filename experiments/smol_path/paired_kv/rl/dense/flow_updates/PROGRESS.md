# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 286/1152 new training batches and 900/6000 clean evaluation episodes.

![Matched fixed-start evaluations](flows.png)

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 68 | 107/256 (41.8%) | 107/177 (60.5%) | 54/160 (33.8%) | 82.9 | 22.3 | 0.2975 | 107/89 | 87.5% | — | 0 |
| D-1000 | Original | 68 | 89/256 (34.8%) | 89/162 (54.9%) | 59/159 (37.1%) | 79.0 | 22.5 | — | — | 100.0% | 0.20% | 0 |
| Drep-1000 | B • Success | 72 | 74/256 (28.9%) | 74/163 (45.4%) | 62/153 (40.5%) | 86.4 | 22.8 | 0.3135 | 74/78 | 100.0% | — | 0 |
| Drep-1000 | Original | 72 | 78/256 (30.5%) | 78/163 (47.9%) | 62/148 (41.9%) | 78.1 | 22.1 | — | — | 100.0% | 0.47% | 0 |
| D-2000 | B • Success | 74 | 90/256 (35.2%) | 90/178 (50.6%) | 55/174 (31.6%) | 83.3 | 22.8 | 0.3296 | 90/75 | 100.0% | — | 1 |
| D-2000 | Original | 74 | 75/256 (29.3%) | 75/154 (48.7%) | 47/147 (32.0%) | 78.7 | 22.0 | — | — | 100.0% | 0.02% | 0 |
| Drep-2000 | B • Success | 72 | 89/256 (34.8%) | 89/163 (54.6%) | 49/155 (31.6%) | 85.5 | 22.5 | 0.3097 | 89/97 | 100.0% | — | 0 |
| Drep-2000 | Original | 72 | 97/256 (37.9%) | 97/172 (56.4%) | 55/164 (33.5%) | 78.2 | 22.6 | — | — | 100.0% | 0.00% | 0 |

## Closed loop without extra action jitter

Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.

Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.

### Fixed starts · round 24

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 38 | 50 |
| D | B • Success | 41 | 45 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 42 | 36 |
| Drep | B • Success | 32 | 44 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 88/200 (44.0%) | 83.86% | 88/153 (57.5%) | 40/147 (27.2%) | 85 | 44 | 46 | 44 |
| D | B • Success | 86/200 (43.0%) | 80.05% | 86/142 (60.6%) | 34/130 (26.2%) | 87 | 51 | 39 | 35 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 78/200 (39.0%) | 79.13% | 78/132 (59.1%) | 33/129 (25.6%) | 74 | 40 | 50 | 38 |
| Drep | B • Success | 76/200 (38.0%) | 81.09% | 76/136 (55.9%) | 44/126 (34.9%) | 80 | 42 | 48 | 34 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -2.0 [-11.0, +7.0] | -8.6 [-20.7, +3.6] | 116 | -1.0 [-12.4, +10.6] | 101 |
| Drep | B vs SFT | -7.0 [-16.0, +2.0] | -16.2 [-29.2, -2.8] | 105 | +15.8 [+1.2, +29.8] | 95 |

### Fixed starts · round 48

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 38 | 38 |
| D | B • Success | 35 | 39 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 41 | 44 |
| Drep | B • Success | 32 | 36 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 76/200 (38.0%) | 81.06% | 76/130 (58.5%) | 39/123 (31.7%) | 62 | 39 | 51 | 37 |
| D | B • Success | 74/200 (37.0%) | 77.04% | 74/131 (56.5%) | 27/122 (22.1%) | 77 | 42 | 48 | 32 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 85/200 (42.5%) | 80.59% | 85/141 (60.3%) | 35/133 (26.3%) | 67 | 43 | 47 | 42 |
| Drep | B • Success | 68/200 (34.0%) | 76.85% | 68/130 (52.3%) | 48/124 (38.7%) | 80 | 41 | 49 | 27 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -8.0 [-16.0, +0.0] | -9.6 [-22.5, +3.4] | 104 | -5.6 [-18.1, +7.7] | 90 |
| Drep | B vs SFT | -11.0 [-20.0, -2.0] | -12.7 [-26.6, +0.9] | 110 | +9.1 [-4.4, +22.7] | 99 |
