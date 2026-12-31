# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 85/1152 new training batches and 0/6000 clean evaluation episodes.

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 17 | 81/256 (31.6%) | 81/165 (49.1%) | 44/153 (28.8%) | 85.6 | 22.7 | 0.3833 | 81/82 | 100.0% | — | 0 |
| D-1000 | Original | 17 | 82/256 (32.0%) | 82/171 (48.0%) | 48/154 (31.2%) | 78.7 | 22.5 | — | — | 100.0% | 0.00% | 0 |
| Drep-1000 | B • Success | 20 | 96/256 (37.5%) | 96/174 (55.2%) | 46/163 (28.2%) | 86.4 | 22.8 | 0.3693 | 96/104 | 100.0% | — | 0 |
| Drep-1000 | Original | 20 | 104/256 (40.6%) | 104/176 (59.1%) | 39/163 (23.9%) | 77.2 | 22.1 | — | — | 100.0% | 0.00% | 0 |
| D-2000 | B • Success | 24 | 96/256 (37.5%) | 96/180 (53.3%) | 44/167 (26.3%) | 85.8 | 22.9 | 0.3482 | 96/87 | 100.0% | — | 0 |
| D-2000 | Original | 24 | 87/256 (34.0%) | 87/171 (50.9%) | 43/162 (26.5%) | 77.7 | 22.0 | — | — | 100.0% | 0.00% | 0 |
| Drep-2000 | B • Success | 24 | 109/256 (42.6%) | 109/173 (63.0%) | 39/160 (24.4%) | 83.6 | 23.0 | 0.3571 | 109/101 | 100.0% | — | 0 |
| Drep-2000 | Original | 24 | 101/256 (39.5%) | 101/180 (56.1%) | 49/171 (28.7%) | 77.8 | 22.5 | — | — | 100.0% | 0.00% | 0 |

## Closed loop without extra action jitter

Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.

Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.
