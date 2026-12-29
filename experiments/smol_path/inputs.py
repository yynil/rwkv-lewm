"""Fixed first operation INSIDE the new world encoder, after the native connector."""

import numpy as np
from torch import nn


def group(x):
    assert x.ndim == 3 and x.shape[1:] == (64, 960)
    return (
        x.reshape(len(x), 4, 2, 4, 2, 960)
        .float()
        .mean((2, 4))
        .reshape(len(x), 16, 960)
        .bfloat16()
    )


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 192), nn.GELU())
        self.pool = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 192, 192), nn.LayerNorm(192)
        )

    def forward(self, x):
        assert x.shape[1:] == (16, 960)
        return self.pool(self.token(x.float()))


def plan(rows, e, b):
    # The first long-window shuffle matches camera prefetch order. No terminal crossing.
    rng = np.random.default_rng(8011 + e)
    bins = {128: [], 64: []}
    for i, row in enumerate(rows):
        n = row["length"]
        shift = int(rng.integers(0, n % 64 + 1)) if e else 0
        bins[128].extend((i, shift + 128 * j) for j in range(n // 128))
        if n % 128 >= 64:
            bins[64].append((i, shift + 128 * (n // 128)))
    assert sum(2 if k == 128 else 1 for k, ids in bins.items() for _ in ids) == sum(
        r["length"] // 64 for r in rows
    )
    chunks = {}
    for k, ids in bins.items():
        if e:
            np.random.default_rng(1000 + e + (0 if k == 128 else 10000)).shuffle(ids)
            # All windows are present. Complete the last training group with a deterministic
            # repeat of the beginning of this epoch. Holdout windows are never repeated.
            ids = ids + ids[: (-len(ids)) % b]
        chunks[k] = [(k, ids[j : j + b]) for j in range(0, len(ids), b)]
    if not e:
        return chunks[128] + chunks[64]
    # Alternate the two shapes after the two initial long-window batches.
    seq = chunks[128][:2]
    tail = chunks[128][2:] + chunks[64]
    rng.shuffle(tail)
    return seq + tail
