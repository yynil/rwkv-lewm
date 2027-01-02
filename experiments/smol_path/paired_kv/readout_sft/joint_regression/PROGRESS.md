# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 3208/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 3904 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 1200 | 802 | 1.497 | 0.43582 | 0.29249 | 0.02067 | 1.86 | 0.0% | 6.625 | 9.84 |
| J2-1000 | 802 | 802 | 1.001 | 0.40999 | 0.28648 | 0.01306 | 4.02 | 0.0% | 6.526 | 11.30 |
| J3-1000 | 1100 | 802 | 1.372 | 0.50195 | 0.35305 | 0.02281 | 3.33 | 0.0% | 6.901 | 9.84 |
| J4-1000 | 802 | 802 | 1.001 | 0.44349 | 0.32678 | 0.01094 | 5.58 | 2.8% | 6.813 | 11.30 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
