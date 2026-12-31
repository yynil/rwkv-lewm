# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 703/1152 new training batches and 3200/6000 clean evaluation episodes.

![Matched fixed-start evaluations](flows.png)

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 96 | 63/256 (24.6%) | 63/156 (40.4%) | 69/150 (46.0%) | 83.6 | 22.5 | 0.3092 | 63/66 | 100.0% | — | 0 |
| D-1000 | Original | 96 | 66/256 (25.8%) | 66/152 (43.4%) | 46/133 (34.6%) | 78.3 | 22.5 | — | — | 100.0% | 1.30% | 0 |
| Drep-1000 | B • Success | 96 | 70/256 (27.3%) | 70/151 (46.4%) | 66/145 (45.5%) | 85.9 | 23.1 | 0.3048 | 70/36 | 100.0% | — | 0 |
| Drep-1000 | Original | 96 | 36/256 (14.1%) | 36/106 (34.0%) | 46/99 (46.5%) | 80.3 | 22.1 | — | — | 100.0% | 1.92% | 1 |
| D-2000 | B • Success | 96 | 76/256 (29.7%) | 76/157 (48.4%) | 39/142 (27.5%) | 86.5 | 22.5 | 0.2925 | 76/59 | 100.0% | — | 1 |
| D-2000 | Original | 96 | 59/256 (23.0%) | 59/139 (42.4%) | 48/127 (37.8%) | 78.2 | 22.0 | — | — | 100.0% | 0.09% | 0 |
| Drep-2000 | B • Success | 96 | 80/256 (31.2%) | 80/157 (51.0%) | 56/146 (38.4%) | 85.3 | 22.6 | 0.2959 | 80/87 | 100.0% | — | 0 |
| Drep-2000 | Original | 96 | 87/256 (34.0%) | 87/165 (52.7%) | 52/153 (34.0%) | 78.4 | 22.6 | — | — | 100.0% | 0.01% | 0 |
| D-1000 | C • Positive | 78 | 72/256 (28.1%) | 72/168 (42.9%) | 59/154 (38.3%) | 78.7 | 21.2 | 0.3214 | 68/64 | 100.0% | — | 1 |
| D-1000 | Original | 78 | 80/256 (31.2%) | 80/161 (49.7%) | 51/151 (33.8%) | 77.9 | 22.5 | — | — | 100.0% | 0.29% | 0 |
| Drep-1000 | C • Positive | 80 | 76/256 (29.7%) | 76/173 (43.9%) | 61/156 (39.1%) | 78.9 | 21.4 | 0.3273 | 72/59 | 100.0% | — | 0 |
| Drep-1000 | Original | 80 | 59/256 (23.0%) | 59/144 (41.0%) | 56/132 (42.4%) | 79.0 | 22.1 | — | — | 100.0% | 0.87% | 0 |
| D-2000 | C • Positive | 80 | 83/256 (32.4%) | 83/165 (50.3%) | 53/152 (34.9%) | 78.0 | 21.4 | 0.3282 | 79/57 | 100.0% | — | 0 |
| D-2000 | Original | 80 | 69/256 (27.0%) | 69/160 (43.1%) | 57/149 (38.3%) | 79.0 | 22.0 | — | — | 100.0% | 0.01% | 0 |
| Drep-2000 | C • Positive | 81 | 87/256 (34.0%) | 87/156 (55.8%) | 43/149 (28.9%) | 78.5 | 21.5 | 0.3148 | 67/89 | 100.0% | — | 0 |
| Drep-2000 | Original | 81 | 93/256 (36.3%) | 93/173 (53.8%) | 60/171 (35.1%) | 78.2 | 22.5 | — | — | 100.0% | 0.06% | 0 |

## Closed loop without extra action jitter

Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.

Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.

### Fixed starts · round 24

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 38 | 50 |
| D | B • Success | 41 | 45 |
| D | C • Positive | 39 | 40 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 42 | 36 |
| Drep | B • Success | 32 | 44 |
| Drep | C • Positive | 43 | 51 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 88/200 (44.0%) | 83.86% | 88/153 (57.5%) | 40/147 (27.2%) | 85 | 44 | 46 | 44 |
| D | B • Success | 86/200 (43.0%) | 80.05% | 86/142 (60.6%) | 34/130 (26.2%) | 87 | 51 | 39 | 35 |
| D | C • Positive | 79/200 (39.5%) | 81.48% | 79/139 (56.8%) | 38/132 (28.8%) | 81 | 42 | 48 | 37 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 78/200 (39.0%) | 79.13% | 78/132 (59.1%) | 33/129 (25.6%) | 74 | 40 | 50 | 38 |
| Drep | B • Success | 76/200 (38.0%) | 81.09% | 76/136 (55.9%) | 44/126 (34.9%) | 80 | 42 | 48 | 34 |
| Drep | C • Positive | 94/200 (47.0%) | 81.01% | 94/146 (64.4%) | 37/139 (26.6%) | 78 | 52 | 38 | 42 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -2.0 [-11.0, +7.0] | -8.6 [-20.7, +3.6] | 116 | -1.0 [-12.4, +10.6] | 101 |
| D | C vs SFT | -5.5 [-14.5, +3.5] | -12.7 [-24.5, -0.9] | 110 | +4.1 [-7.4, +15.8] | 98 |
| D | C vs B | -3.5 [-11.0, +4.5] | -6.1 [-17.3, +5.1] | 115 | -1.0 [-14.8, +12.6] | 100 |
| Drep | B vs SFT | -7.0 [-16.0, +2.0] | -16.2 [-29.2, -2.8] | 105 | +15.8 [+1.2, +29.8] | 95 |
| Drep | C vs SFT | +2.0 [-7.5, +11.5] | -3.4 [-15.6, +8.6] | 116 | -1.9 [-13.3, +9.6] | 105 |
| Drep | C vs B | +9.0 [+0.0, +18.0] | +11.7 [-0.9, +23.8] | 111 | -7.7 [-20.4, +5.1] | 104 |

### Fixed starts · round 48

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 38 | 38 |
| D | B • Success | 35 | 39 |
| D | C • Positive | 40 | 36 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 41 | 44 |
| Drep | B • Success | 32 | 36 |
| Drep | C • Positive | 41 | 41 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 76/200 (38.0%) | 81.06% | 76/130 (58.5%) | 39/123 (31.7%) | 62 | 39 | 51 | 37 |
| D | B • Success | 74/200 (37.0%) | 77.04% | 74/131 (56.5%) | 27/122 (22.1%) | 77 | 42 | 48 | 32 |
| D | C • Positive | 76/200 (38.0%) | 78.13% | 76/135 (56.3%) | 30/124 (24.2%) | 76 | 37 | 53 | 39 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 85/200 (42.5%) | 80.59% | 85/141 (60.3%) | 35/133 (26.3%) | 67 | 43 | 47 | 42 |
| Drep | B • Success | 68/200 (34.0%) | 76.85% | 68/130 (52.3%) | 48/124 (38.7%) | 80 | 41 | 49 | 27 |
| Drep | C • Positive | 82/200 (41.0%) | 78.95% | 82/135 (60.7%) | 42/127 (33.1%) | 75 | 45 | 45 | 37 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -8.0 [-16.0, +0.0] | -9.6 [-22.5, +3.4] | 104 | -5.6 [-18.1, +7.7] | 90 |
| D | C vs SFT | -7.0 [-16.5, +2.5] | -5.6 [-19.2, +8.4] | 108 | -6.5 [-19.3, +6.6] | 93 |
| D | C vs B | +1.0 [-7.0, +9.5] | -0.9 [-13.8, +12.1] | 107 | -1.1 [-13.3, +10.9] | 94 |
| Drep | B vs SFT | -11.0 [-20.0, -2.0] | -12.7 [-26.6, +0.9] | 110 | +9.1 [-4.4, +22.7] | 99 |
| Drep | C vs SFT | -4.0 [-13.5, +5.0] | -5.4 [-17.9, +7.0] | 111 | +3.0 [-10.8, +16.8] | 99 |
| Drep | C vs B | +7.0 [-1.0, +15.0] | +6.7 [-7.1, +20.2] | 105 | -5.2 [-18.9, +8.6] | 97 |

### Fixed starts · round 72

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 30 | 38 |
| D | B • Success | 29 | 26 |
| D | C • Positive | 29 | 31 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 29 | 29 |
| Drep | B • Success | 23 | 36 |
| Drep | C • Positive | 28 | 34 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 68/200 (34.0%) | 78.95% | 68/125 (54.4%) | 45/120 (37.5%) | 58 | 41 | 49 | 27 |
| D | B • Success | 55/200 (27.5%) | 77.97% | 55/118 (46.6%) | 42/107 (39.3%) | 61 | 32 | 58 | 23 |
| D | C • Positive | 60/200 (30.0%) | 77.30% | 60/116 (51.7%) | 30/107 (28.0%) | 63 | 31 | 59 | 29 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 58/200 (29.0%) | 77.84% | 58/116 (50.0%) | 36/103 (35.0%) | 59 | 32 | 58 | 26 |
| Drep | B • Success | 59/200 (29.5%) | 79.67% | 59/132 (44.7%) | 45/117 (38.5%) | 75 | 33 | 57 | 26 |
| Drep | C • Positive | 62/200 (31.0%) | 77.74% | 62/116 (53.4%) | 42/107 (39.3%) | 56 | 36 | 54 | 26 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -17.5 [-26.0, -9.0] | -19.4 [-31.6, -6.7] | 98 | +7.1 [-7.8, +21.9] | 84 |
| D | C vs SFT | -15.0 [-24.0, -6.0] | -10.3 [-24.7, +4.4] | 97 | -2.4 [-16.0, +11.2] | 84 |
| D | C vs B | +2.5 [-6.0, +11.0] | +6.8 [-9.9, +23.5] | 88 | -11.8 [-28.2, +4.3] | 76 |
| Drep | B vs SFT | -15.5 [-24.0, -7.0] | -20.4 [-31.4, -9.0] | 108 | +13.0 [-1.1, +27.5] | 92 |
| Drep | C vs SFT | -14.0 [-23.0, -5.0] | -9.3 [-23.2, +5.2] | 97 | +3.5 [-9.6, +16.9] | 85 |
| Drep | C vs B | +1.5 [-6.5, +9.5] | +8.4 [-4.5, +22.0] | 95 | +0.0 [-14.1, +14.6] | 82 |

### Fixed starts · round 96

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 46 | 44 |
| D | FPO λ .95 | 13 | 11 |
| D | B • Success | 29 | 30 |
| Drep | 40k SFT | 46 | 44 |
| Drep | FPO λ .95 | 12 | 27 |
| Drep | B • Success | 24 | 20 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| D | FPO λ .95 | 24/200 (12.0%) | 71.84% | 24/78 (30.8%) | 34/71 (47.9%) | 39 | 14 | 76 | 10 |
| D | B • Success | 59/200 (29.5%) | 78.69% | 59/127 (46.5%) | 45/116 (38.8%) | 62 | 28 | 62 | 31 |
| Drep | 40k SFT | 90/200 (45.0%) | 81.11% | 90/139 (64.7%) | 36/127 (28.3%) | 67 | 90 | 0 | 0 |
| Drep | FPO λ .95 | 39/200 (19.5%) | 71.68% | 39/97 (40.2%) | 35/90 (38.9%) | 51 | 20 | 70 | 19 |
| Drep | B • Success | 44/200 (22.0%) | 77.00% | 44/105 (41.9%) | 49/100 (49.0%) | 43 | 26 | 64 | 18 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -15.5 [-25.0, -6.0] | -25.7 [-37.7, -13.6] | 101 | +14.0 [+0.0, +27.6] | 86 |
| Drep | B vs SFT | -23.0 [-31.5, -14.5] | -22.1 [-37.3, -6.6] | 86 | +21.8 [+10.0, +34.2] | 78 |

### Reserved starts · round 96

| Stream | Arm | Wins / 100 · seed 1000 | Wins / 100 · seed 2000 |
| --- | --- | --- | --- |
| D | 40k SFT | 45 | 42 |
| D | FPO λ .95 | 21 | 19 |
| D | B • Success | 24 | 26 |
| Drep | 40k SFT | 45 | 42 |
| Drep | FPO λ .95 | 12 | 26 |
| Drep | B • Success | 25 | 26 |

| Family | Cell | Success | Peak | After 90% | Stall 24 | Slip | Kept | Lost | New |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D | 40k SFT | 87/200 (43.5%) | 81.02% | 87/138 (63.0%) | 35/130 (26.9%) | 82 | 87 | 0 | 0 |
| D | FPO λ .95 | 40/200 (20.0%) | 73.93% | 40/86 (46.5%) | 33/78 (42.3%) | 44 | 21 | 66 | 19 |
| D | B • Success | 50/200 (25.0%) | 77.68% | 50/105 (47.6%) | 32/95 (33.7%) | 52 | 25 | 62 | 25 |
| Drep | 40k SFT | 87/200 (43.5%) | 81.02% | 87/138 (63.0%) | 35/130 (26.9%) | 82 | 87 | 0 | 0 |
| Drep | FPO λ .95 | 38/200 (19.0%) | 71.24% | 38/80 (47.5%) | 26/75 (34.7%) | 43 | 19 | 68 | 19 |
| Drep | B • Success | 51/200 (25.5%) | 77.03% | 51/100 (51.0%) | 41/95 (43.2%) | 40 | 29 | 58 | 22 |

| Family | Contrast | Success | Conversion | Common n | Stall 24 | Eligible n |
| --- | --- | --- | --- | --- | --- | --- |
| D | B vs SFT | -18.5 [-27.0, -9.5] | -18.1 [-33.0, -2.6] | 83 | +6.8 [-9.7, +23.2] | 74 |
| Drep | B vs SFT | -18.0 [-26.0, -10.0] | -13.6 [-27.3, +0.0] | 81 | +18.7 [+5.2, +32.0] | 75 |
