"""The same two real, complete training batches on both devices. No validation trajectories."""

import numpy as np
from push_data import Push
from episodes import batch, order, BATCH
from pair import atomic, writejson
from pathlib import Path
from windows import digest

if __name__ == "__main__":
    d = Push()
    ids = order(d, 1)
    out = Path("results")
    meta = dict(data=d.info, sha=[])
    for j in range(2):
        raw = batch(d, ids[BATCH * j : BATCH * (j + 1)])
        print(j, raw.counts, flush=True)
        path = out / f"batch{j}.npz"
        atomic(
            path,
            lambda f: np.savez_compressed(
                f,
                ids=raw.ids,
                counts=raw.counts,
                pixels=raw.pixels.numpy(),
                actions=raw.actions.numpy(),
            ),
        )
        meta["sha"].append(digest(np.fromfile(path, np.uint8)))
    writejson(out / "fixture.json", meta)
