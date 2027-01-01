# PushT · What does the action expert need?

Verified 27256/320000 SFT updates and 400/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Completed stages are pending.

![Training loss, clipping, success and coverage](readouts.png)

Training curves use 250-update bins weighted by update count. The table reports up to 500 recent updates through the durable checkpoint. Throughput excludes evaluation and checkpoint writes.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 6413 | 0.18145 | 0.0% | 142.5 | 6.80 |
| B | 1000 | 7215 | 0.20983 | 0.0% | 141.7 | 6.78 |
| C | 1000 | 7215 | 0.20862 | 0.0% | 145.0 | 6.80 |
| D | 1000 | 6413 | 0.22614 | 0.0% | 147.6 | 6.80 |
| A | 2000 | 0 | — | — | — | — |
| B | 2000 | 0 | — | — | — | — |
| C | 2000 | 0 | — | — | — | — |
| D | 2000 | 0 | — | — | — | — |

## Fixed starts

Each row covers 100 starts. Peak and final coverage are episode means. Wins vs A show kept, lost and gained successes. A dash indicates a pending comparison.

| Step | Seed | Arm | Success | Peak | Final | Won / ≥90% | Stall / eligible | Slips | Wins vs A |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 5000 | 1000 | A | 4% | 52.6% | 35.6% | 4/12 | 0/10 | 8 | — |
| 5000 | 1000 | B | 1% | 48.8% | 29.6% | 1/5 | 0/5 | 4 | 0/4/1 |
| 5000 | 1000 | C | 1% | 52.2% | 34.7% | 1/4 | 0/2 | 1 | 0/4/1 |
| 5000 | 1000 | D | 2% | 54.1% | 33.3% | 2/11 | 0/10 | 10 | 0/4/2 |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
