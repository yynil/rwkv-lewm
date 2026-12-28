import os
import torch
import numpy as np
from curriculum import BANK, Three, make_batch, read
from bank import sha
from types import SimpleNamespace


def real(device, n, t, anchor):
    spec = read(BANK / "spec.json")
    d = SimpleNamespace(info=spec["data"])
    m = spec["jobs"]["train"][:n]
    manifest = [dict(**r, sha=sha(BANK / "train" / r["file"])) for r in m]
    raw = make_batch(d, manifest, np.arange(n) * 256, t, anchor)
    models = Three(d, device, "test")
    rows = models.step(raw, check=True, initial=True)
    for arm, row in rows.items():
        print(
            arm,
            t,
            {k: row[k] for k in ("loss", "pred", "ar64", "target_grad", "boundary_grad", "wall_s")},
            flush=True,
        )
    if device == "cpu":
        second = models.step(raw, check=True)
        print("second seam", {a: r["boundary_grad"] for a, r in second.items()})
    return rows


if __name__ == "__main__":
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    real("cpu", 2, 64, 0)
