# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 0/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 20 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 10 | 0 | 0.012 | 1.12053 | 0.85054 | 0.05715 | 2.66 | 0.0% | — | 9.84 |
| J3-1000 | 10 | 0 | 0.012 | 1.07003 | 0.80008 | 0.05714 | 11.36 | 90.0% | — | 9.84 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
