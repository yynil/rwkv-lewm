# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 143/1152 new training batches and 400/6000 clean evaluation episodes.

![Matched fixed-start evaluations](flows.png)

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 33 | 93/256 (36.3%) | 93/166 (56.0%) | 38/161 (23.6%) | 82.6 | 23.1 | 0.3583 | 93/85 | 100.0% | — | 0 |
| D-1000 | Original | 33 | 85/256 (33.2%) | 85/165 (51.5%) | 48/157 (30.6%) | 78.8 | 22.5 | — | — | 100.0% | 0.00% | 0 |
| Drep-1000 | B • Success | 35 | 96/256 (37.5%) | 96/168 (57.1%) | 44/158 (27.8%) | 83.3 | 23.4 | 0.3674 | 96/93 | 100.0% | — | 0 |
| Drep-1000 | Original | 35 | 93/256 (36.3%) | 93/174 (53.4%) | 52/167 (31.1%) | 78.0 | 22.1 | — | — | 100.0% | 0.00% | 0 |
| D-2000 | B • Success | 39 | 95/256 (37.1%) | 95/184 (51.6%) | 54/172 (31.4%) | 83.9 | 22.7 | 0.3687 | 95/88 | 100.0% | — | 0 |
| D-2000 | Original | 39 | 88/256 (34.4%) | 88/178 (49.4%) | 53/168 (31.5%) | 78.8 | 22.0 | — | — | 100.0% | 0.00% | 0 |
| Drep-2000 | B • Success | 36 | 107/256 (41.8%) | 107/189 (56.6%) | 43/181 (23.8%) | 83.4 | 23.4 | 0.3637 | 107/110 | 100.0% | — | 0 |
| Drep-2000 | Original | 36 | 110/256 (43.0%) | 110/193 (57.0%) | 52/184 (28.3%) | 77.2 | 22.5 | — | — | 100.0% | 0.00% | 0 |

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
