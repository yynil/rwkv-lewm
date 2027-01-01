# PushT · What does the action expert need?

Verified 4010/320000 SFT updates and 0/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Completed stages are pending.

![Training loss, clipping, success and coverage](readouts.png)

Training curves use 250-update bins weighted by update count. The table reports up to 500 recent updates through the durable checkpoint. Throughput excludes evaluation and checkpoint writes.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 802 | 0.50508 | 0.8% | 137.5 | 6.80 |
| B | 1000 | 1604 | 0.44606 | 2.0% | 136.4 | 6.78 |
| C | 1000 | 802 | 0.51063 | 1.0% | 137.8 | 6.80 |
| D | 1000 | 802 | 0.51020 | 0.8% | 142.8 | 6.80 |
| A | 2000 | 0 | — | — | — | — |
| B | 2000 | 0 | — | — | — | — |
| C | 2000 | 0 | — | — | — | — |
| D | 2000 | 0 | — | — | — | — |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
