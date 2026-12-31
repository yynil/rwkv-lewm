# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 184/1152 new training batches and 400/6000 clean evaluation episodes.

![Matched fixed-start evaluations](flows.png)

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 43 | 96/256 (37.5%) | 96/170 (56.5%) | 46/162 (28.4%) | 83.2 | 22.4 | 0.3359 | 96/106 | 100.0% | — | 0 |
| D-1000 | Original | 43 | 106/256 (41.4%) | 106/179 (59.2%) | 58/168 (34.5%) | 78.5 | 22.5 | — | — | 100.0% | 0.00% | 0 |
| Drep-1000 | B • Success | 45 | 93/256 (36.3%) | 93/178 (52.2%) | 46/168 (27.4%) | 81.1 | 22.7 | 0.3614 | 93/86 | 100.0% | — | 0 |
| Drep-1000 | Original | 45 | 86/256 (33.6%) | 86/174 (49.4%) | 59/160 (36.9%) | 78.1 | 22.1 | — | — | 100.0% | 0.02% | 0 |
| D-2000 | B • Success | 48 | 93/256 (36.3%) | 93/171 (54.4%) | 43/146 (29.5%) | 82.6 | 22.2 | 0.3448 | 93/86 | 100.0% | — | 0 |
| D-2000 | Original | 48 | 86/256 (33.6%) | 86/164 (52.4%) | 53/152 (34.9%) | 78.2 | 21.9 | — | — | 100.0% | 0.00% | 0 |
| Drep-2000 | B • Success | 48 | 86/256 (33.6%) | 86/178 (48.3%) | 38/166 (22.9%) | 80.5 | 22.4 | 0.3348 | 86/96 | 100.0% | — | 0 |
| Drep-2000 | Original | 48 | 96/256 (37.5%) | 96/176 (54.5%) | 31/162 (19.1%) | 78.6 | 22.6 | — | — | 100.0% | 0.00% | 0 |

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
