# PushT · What does the action expert need?

Verified 60460/320000 SFT updates and 1200/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Completed stages are pending.

![Training loss, clipping, success and coverage](readouts.png)

Training curves use 250-update bins weighted by update count. The table reports up to 500 recent updates through the durable checkpoint. Throughput excludes evaluation and checkpoint writes.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 15000 | 0.06527 | 0.0% | 145.0 | 6.80 |
| B | 1000 | 15230 | 0.09033 | 0.0% | 141.9 | 6.78 |
| C | 1000 | 15230 | 0.08910 | 0.0% | 142.1 | 6.80 |
| D | 1000 | 15000 | 0.08459 | 0.0% | 146.9 | 6.80 |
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
| 10000 | 1000 | A | 35% | 80.4% | 73.5% | 35/65 | 23/63 | 35 | — |
| 10000 | 1000 | B | 11% | 65.5% | 55.0% | 11/25 | 6/24 | 18 | 4/31/7 |
| 10000 | 1000 | C | 15% | 69.8% | 58.5% | 15/39 | 6/34 | 22 | 9/26/6 |
| 10000 | 1000 | D | 6% | 69.5% | 57.2% | 6/29 | 7/28 | 22 | 1/34/5 |
| 15000 | 1000 | A | 32% | 83.7% | 76.7% | 32/73 | 29/69 | 45 | — |
| 15000 | 1000 | B | 14% | 67.9% | 59.1% | 14/40 | 5/32 | 22 | 3/29/11 |
| 15000 | 1000 | C | 11% | 70.4% | 58.9% | 11/39 | 7/37 | 29 | 7/25/4 |
| 15000 | 1000 | D | 15% | 72.4% | 61.4% | 15/47 | 7/40 | 33 | 6/26/9 |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
