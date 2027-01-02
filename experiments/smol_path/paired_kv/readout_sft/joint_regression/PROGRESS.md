# PushT · Joint adaptation and action regression

[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)

Verified 6416/320000 checkpointed updates and 0/8000 closed-loop episodes.

Observed 6512 formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.

## Training

J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.

The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.

| Fit | Step | Saved | Passes | Joint | Action | JEPA | Grad | Clip | s/batch | GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| J1-1000 | 1700 | 1604 | 2.121 | 0.37974 | 0.24649 | 0.01622 | 1.83 | 0.0% | 6.642 | 9.84 |
| J2-1000 | 1604 | 1604 | 2.001 | 0.30064 | 0.21038 | 0.00947 | 2.17 | 0.0% | 6.566 | 11.30 |
| J3-1000 | 1604 | 1604 | 2.001 | 0.44276 | 0.30517 | 0.01789 | 3.18 | 0.0% | 6.930 | 9.84 |
| J4-1000 | 1604 | 1604 | 2.001 | 0.31591 | 0.22911 | 0.00796 | 3.20 | 0.0% | 6.791 | 11.30 |

![Loss and closed-loop curves](curves.png)

The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.
