"""Packed, sorted, time-major episodes. No pixels, targets or actions for padding."""

from dataclasses import dataclass
import numpy as np
import torch
from pair import SEED

BATCH = 128
STRIDE = 5
CUT = 8


@dataclass
class Batch:
    ids: np.ndarray
    counts: tuple
    pixels: torch.Tensor
    actions: torch.Tensor


def order(ds, epoch):
    return np.random.default_rng(SEED + epoch - 1).permutation(ds.episodes["train"])


def layout(ds, ids):
    ids = np.asarray(ids, dtype=np.int64)
    assert len(np.unique(ids)) == len(ids) > 0
    steps = (ds.lengths[ids].astype(np.int64) - 1) // STRIDE
    ix = np.argsort(-steps, kind="stable")
    ids, steps = ids[ix], steps[ix]
    assert steps[-1] > 0
    counts = tuple(int((steps >= t).sum()) for t in range(steps[0] + 1))
    fids = [ds.starts[ids[:n]] + STRIDE * t for t, n in enumerate(counts)]
    frames = np.concatenate(fids)
    starts = np.concatenate([ts[:n] for ts, n in zip(fids, counts[1:])])
    assert np.array_equal(starts + STRIDE, frames[len(ids) :])
    assert np.array_equal(ds.ids[starts], ds.ids[starts + STRIDE])
    assert len(starts) == steps.sum()
    return ids, counts, frames, starts


def batch(ds, ids):
    ids, counts, frames, starts = layout(ds, ids)
    actions = ds.action[starts[:, None] + np.arange(STRIDE)].reshape(len(starts), 10)
    assert np.isfinite(actions).all()
    pixels = np.empty((len(frames), 224, 224, 3), dtype=np.uint8)
    for i, t in enumerate(frames):
        pixels[i] = ds.frames.get(t)
    return Batch(ids, counts, torch.from_numpy(pixels), torch.from_numpy(actions))


def pack(x, sizes, fill=0.0):
    """Only used inside causal dynamics. BatchNorm and losses see compact rows."""
    width = sizes[0]
    return torch.stack(
        [
            torch.cat([q, q.new_full((width - n, q.shape[1]), fill)]) if n < width else q
            for q, n in zip(x.split(sizes), sizes)
        ],
        dim=1,
    )


def compact(x, sizes):
    return torch.cat([x[:n, t] for t, n in enumerate(sizes)])


def edges(counts):
    for t in range(0, len(counts) - 1, CUT):
        yield t, counts[t + 1 : t + 1 + CUT]


def antecedents(x, counts):
    parts = x.split(counts)
    return torch.cat([q[:n] for q, n in zip(parts, counts[1:])])
