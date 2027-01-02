# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 4812/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 6158 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 1604 | 1604 | 2.001 | 0.38934 | 0.25535 | 0.01675 | 1.81 | 0.0% | 6.620 | 9.84 |
| J2-1000 | 1550 | 802 | 1.934 | 0.30890 | 0.21567 | 0.00986 | 2.23 | 0.0% | 6.570 | 11.30 |
| J3-1000 | 1604 | 1604 | 2.001 | 0.44276 | 0.30517 | 0.01789 | 3.18 | 0.0% | 6.930 | 9.84 |
| J4-1000 | 1400 | 802 | 1.747 | 0.34714 | 0.25266 | 0.00875 | 3.44 | 0.0% | 6.813 | 11.30 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
