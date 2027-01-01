# PushT · What does the action expert need?

Verified 20611/320000 SFT updates and 200/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Completed stages are pending.

![Training loss, clipping, success and coverage](readouts.png)

Training curves use 250-update bins weighted by update count. The table reports up to 500 recent updates through the durable checkpoint. Throughput excludes evaluation and checkpoint writes.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 5000 | 0.22738 | 0.0% | 138.2 | 6.80 |
| B | 1000 | 5611 | 0.26287 | 0.0% | 143.4 | 6.78 |
| C | 1000 | 5000 | 0.27798 | 0.0% | 138.8 | 6.80 |
| D | 1000 | 5000 | 0.27387 | 0.0% | 140.6 | 6.80 |
| A | 2000 | 0 | — | — | — | — |
| B | 2000 | 0 | — | — | — | — |
| C | 2000 | 0 | — | — | — | — |
| D | 2000 | 0 | — | — | — | — |

## Fixed starts

Each row covers 100 starts. Peak and final coverage are episode means. Wins vs A show kept, lost and gained successes. A dash indicates a pending comparison.

| Step | Seed | Arm | Success | Peak | Final | Won / ≥90% | Stall / eligible | Slips | Wins vs A |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 5000 | 1000 | B | 1% | 48.8% | 29.6% | 1/5 | 0/5 | 4 | — |
| 5000 | 1000 | C | 1% | 52.2% | 34.7% | 1/4 | 0/2 | 1 | — |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
