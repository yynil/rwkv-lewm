# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 0/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 650 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 350 | 0 | 0.437 | 0.71500 | 0.48376 | 0.05297 | 1.91 | 0.0% | 6.628 | 9.84 |
| J3-1000 | 300 | 0 | 0.374 | 0.86509 | 0.62275 | 0.05542 | 10.89 | 48.0% | 6.880 | 9.84 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
