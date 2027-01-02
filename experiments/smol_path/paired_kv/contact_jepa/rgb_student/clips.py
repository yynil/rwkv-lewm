"""Recover continuous 7-frame, 6-action windows for the offline teacher pairs."""

from pathlib import Path
import argparse
import os
import numpy as np


def clips(archive, teacher, out):
    files = sorted(archive.glob("*.npz"))
    assert len(files) == 1056
    buckets = []
    for group, fs in enumerate(np.array_split(files, 66)):
        rng = np.random.default_rng(53500 + group)
        with np.load(teacher / f"{group:03}.npz") as labels:
            p, acts, val = labels["pose"], labels["command"], labels["val"]
        k = 0
        for path in fs:
            with np.load(path) as raw:
                poses = raw["state"][:, :5].astype("f")
                commands = raw["action"].astype("f")
                lengths, seeds = raw["lengths"], raw["seeds"]
            i = j = 0
            for L, seed in zip(lengths, seeds, strict=True):
                if L >= 4:
                    for lo, hi in [
                        (0, min(32, L - 3)),
                        (0, L - 3),
                        (max(0, L - 63), L - 3),
                    ]:
                        t = int(rng.integers(lo, hi))
                        assert np.array_equal(commands[j + t : j + t + 4], acts[k])
                        assert (seed % 10 == 0) == val[k]
                        if t >= 2:
                            buckets.append(
                                (
                                    poses[i + t - 2 : i + t + 5].copy(),
                                    commands[j + t - 2 : j + t + 4].copy(),
                                    p[k],
                                    seed,
                                )
                            )
                        k += 1
                i += L + 1
                j += L
            assert i == len(poses) and j == len(commands)
        assert k == len(p)
    world, a, y, ids = map(np.asarray, zip(*buckets))
    assert world.shape[1:] == (7, 5) and a.shape[1:] == (6, 2)
    assert ids.max() < 42000000
    assert all(np.isfinite(t).all() for t in (world, a, y))
    with open(out.with_suffix(".part"), "wb") as f:
        np.savez(f, world=world, actions=a, labels=y, seeds=ids)
    os.replace(out.with_suffix(".part"), out)
    print(
        "training, validation",
        int((ids % 10 != 0).sum()),
        int((ids % 10 == 0).sum()),
        "starts",
        len(set(ids)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("archive", "teacher", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    clips(**vars(args))
