# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 2406/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 3156 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 802 | 802 | 1.001 | 0.48553 | 0.32706 | 0.02838 | 1.92 | 0.0% | 6.615 | 9.84 |
| J2-1000 | 802 | 802 | 1.001 | 0.40999 | 0.28648 | 0.01306 | 4.02 | 0.0% | 6.526 | 11.30 |
| J3-1000 | 802 | 802 | 1.001 | 0.55204 | 0.38801 | 0.03109 | 3.59 | 0.0% | 6.878 | 9.84 |
| J4-1000 | 750 | 0 | 0.936 | 0.45854 | 0.33829 | 0.01142 | 6.21 | 5.5% | 6.793 | 11.30 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
