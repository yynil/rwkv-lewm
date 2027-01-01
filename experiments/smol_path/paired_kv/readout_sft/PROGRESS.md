# PushT · What does the action expert need?

Verified 180000/320000 SFT updates and 3200/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Completed stages are fit1000.

![Training loss, clipping, success and coverage](readouts.png)

Training curves use 250-update bins weighted by update count. The table reports up to 500 recent updates through the durable checkpoint. Throughput excludes evaluation and checkpoint writes.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 40000 | 0.05306 | 0.0% | 142.6 | 6.80 |
| B | 1000 | 40000 | 0.07140 | 0.0% | 141.2 | 6.78 |
| C | 1000 | 40000 | 0.07035 | 0.0% | 144.0 | 6.80 |
| D | 1000 | 40000 | 0.06740 | 0.0% | 146.5 | 6.80 |
| A | 2000 | 5000 | 0.22674 | 0.0% | 138.4 | 6.80 |
| B | 2000 | 5000 | 0.28005 | 0.0% | 138.4 | 6.78 |
| C | 2000 | 5000 | 0.27607 | 0.0% | 138.0 | 6.80 |
| D | 2000 | 5000 | 0.27256 | 0.0% | 143.3 | 6.80 |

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
| 20000 | 1000 | A | 40% | 77.5% | 73.4% | 40/65 | 22/64 | 38 | — |
| 20000 | 1000 | B | 22% | 70.7% | 61.2% | 22/41 | 8/39 | 22 | 10/30/12 |
| 20000 | 1000 | C | 15% | 73.3% | 64.7% | 15/47 | 8/42 | 32 | 10/30/5 |
| 20000 | 1000 | D | 19% | 74.8% | 64.4% | 19/52 | 8/47 | 35 | 8/32/11 |
| 25000 | 1000 | A | 34% | 81.8% | 77.9% | 34/72 | 23/63 | 36 | — |
| 25000 | 1000 | B | 17% | 70.8% | 60.1% | 17/40 | 8/37 | 24 | 6/28/11 |
| 25000 | 1000 | C | 23% | 74.1% | 66.1% | 23/50 | 6/46 | 26 | 5/29/18 |
| 25000 | 1000 | D | 21% | 74.5% | 65.4% | 21/51 | 10/46 | 29 | 7/27/14 |
| 30000 | 1000 | A | 44% | 80.7% | 76.8% | 44/71 | 24/63 | 34 | — |
| 30000 | 1000 | B | 18% | 68.1% | 59.2% | 18/45 | 7/44 | 27 | 7/37/11 |
| 30000 | 1000 | C | 16% | 70.4% | 59.5% | 16/46 | 8/40 | 26 | 9/35/7 |
| 30000 | 1000 | D | 19% | 73.2% | 62.6% | 19/51 | 16/48 | 33 | 10/34/9 |
| 35000 | 1000 | A | 47% | 78.6% | 73.9% | 47/68 | 26/66 | 35 | — |
| 35000 | 1000 | B | 14% | 70.9% | 60.2% | 14/47 | 13/45 | 36 | 9/38/5 |
| 35000 | 1000 | C | 22% | 74.3% | 65.4% | 22/53 | 12/48 | 32 | 12/35/10 |
| 35000 | 1000 | D | 26% | 75.2% | 67.3% | 26/55 | 12/51 | 32 | 15/32/11 |
| 40000 | 1000 | A | 37% | 80.6% | 74.9% | 37/73 | 33/70 | 46 | — |
| 40000 | 1000 | B | 25% | 73.2% | 65.1% | 25/56 | 16/52 | 34 | 9/28/16 |
| 40000 | 1000 | C | 22% | 74.6% | 64.6% | 22/46 | 12/43 | 24 | 12/25/10 |
| 40000 | 1000 | D | 16% | 72.0% | 60.2% | 16/50 | 5/47 | 31 | 6/31/10 |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
