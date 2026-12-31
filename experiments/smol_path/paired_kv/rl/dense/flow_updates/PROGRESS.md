# PushT · Success replay, positive credit and per-draw ratios

[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)

Verified 5/1152 new training batches and 0/6000 clean evaluation episodes.

## Training with exploration

Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.

| Fit | Cell | Round | Success | After 90% | Stall 24 | Collect s | Update s | CFM | Online / replay selected | Grad > 1 | Ratio outside | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1000 | B • Success | 1 | 10/32 (31.2%) | 10/21 (47.6%) | 3/18 (16.7%) | 97.0 | 22.2 | 0.3760 | 10/10 | 100.0% | — | 0 |
| D-1000 | Original | 1 | 10/32 (31.2%) | 10/21 (47.6%) | 3/18 (16.7%) | 82.9 | 22.7 | — | — | 100.0% | 0.00% | 0 |
| Drep-1000 | B • Success | 1 | 5/32 (15.6%) | 5/17 (29.4%) | 5/16 (31.2%) | 97.2 | 21.0 | 0.4332 | 5/5 | 100.0% | — | 0 |
| Drep-1000 | Original | 1 | 5/32 (15.6%) | 5/17 (29.4%) | 5/16 (31.2%) | 82.6 | 22.2 | — | — | 100.0% | 0.00% | 0 |
| D-2000 | B • Success | 2 | 25/64 (39.1%) | 25/50 (50.0%) | 18/50 (36.0%) | 86.2 | 22.5 | 0.3259 | 25/28 | 100.0% | — | 0 |
| D-2000 | Original | 2 | 28/64 (43.8%) | 28/49 (57.1%) | 11/47 (23.4%) | 79.0 | 22.1 | — | — | 100.0% | 0.00% | 0 |
| Drep-2000 | B • Success | 1 | 21/32 (65.6%) | 21/28 (75.0%) | 8/27 (29.6%) | 83.6 | 24.1 | 0.3483 | 21/21 | 100.0% | — | 0 |
| Drep-2000 | Original | 1 | 21/32 (65.6%) | 21/28 (75.0%) | 8/27 (29.6%) | 75.6 | 22.8 | — | — | 100.0% | 0.00% | 0 |

## Closed loop without extra action jitter

Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.

Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.
