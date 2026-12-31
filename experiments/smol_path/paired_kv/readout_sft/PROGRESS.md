# PushT · What does the action expert need?

Verified 0/320000 SFT updates and 0/8000 closed-loop episodes.

[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds

A uses direct visual features plus layer outputs. B uses final H. C uses H and current Z. D uses only layer outputs.

Queued after [B, C and D flow updates](../rl/dense/flow_updates/PROGRESS.md) and independent verification of their archives.

No formal SFT results yet. Local interface tests are excluded from all counts.

| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| A | 1000 | 0 | — | — | — | — |
| B | 1000 | 0 | — | — | — | — |
| C | 1000 | 0 | — | — | — | — |
| D | 1000 | 0 | — | — | — | — |
| A | 2000 | 0 | — | — | — | — |
| B | 2000 | 0 | — | — | — | — |
| C | 2000 | 0 | — | — | — | — |
| D | 2000 | 0 | — | — | — | — |

All comparisons use the same initial scene and full flow noise stream for each start. SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.

Reserved scenes were used in prior studies. Only the current experiment holds them back.
