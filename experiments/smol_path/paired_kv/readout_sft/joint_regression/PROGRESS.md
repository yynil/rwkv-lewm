# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 3208/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 3454 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 950 | 802 | 1.185 | 0.46364 | 0.31297 | 0.02440 | 1.89 | 0.0% | 6.632 | 9.84 |
| J2-1000 | 802 | 802 | 1.001 | 0.40999 | 0.28648 | 0.01306 | 4.02 | 0.0% | 6.526 | 11.30 |
| J3-1000 | 900 | 802 | 1.123 | 0.53162 | 0.37418 | 0.02747 | 3.32 | 0.0% | 6.878 | 9.84 |
| J4-1000 | 802 | 802 | 1.001 | 0.44349 | 0.32678 | 0.01094 | 5.58 | 2.8% | 6.813 | 11.30 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
