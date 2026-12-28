"""Each GPU evaluates whole four-case batches at their original indices and seeds."""

import hashlib
import json
import sys
import time
from pathlib import Path

from device import ROOT, lease

FIRST_REMOTE = 32
DATA = ROOT / "stage"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def run(index, epoch):
    from unittest.mock import patch

    import arms_abc as abc
    import evaluate_abc as ev
    import numpy as np
    import torch
    from pair import writejson
    from push_data import Push

    d = Push()
    cfg = read(DATA / "config.json")
    sig = abc.signature()
    mismatch = {k for k in sig.keys() | cfg["code"].keys() if sig.get(k) != cfg["code"].get(k)}
    assert mismatch == {"../stateful_cuda/build/x070.so"}, mismatch
    assert d.info == cfg["data"] and cfg["arms"] == list("ABC")
    tasks = ev.cases(d)
    assert tasks == read(DATA / "tasks.json") and len(tasks) == 111
    with np.load(DATA / "ranking.npz") as rank:
        u, true = rank["u"], rank["true"]
    assert u.shape == (111, 32, 5, 10) and true.shape == (111, 32)
    assert np.array_equal(u, np.random.default_rng(1871).normal(size=u.shape).astype("f"))
    out = ROOT / "results" / (f"controllers-{epoch:02}" if epoch == 10 else "proof-08")
    out.mkdir(exist_ok=True, parents=True)
    ev.RUN = DATA
    hashes = {}
    for arm in abc.ARMS:
        path = DATA / f"cal-{epoch:02}-{arm}.pt"
        ready = DATA / f"ready-{arm}.json"
        if epoch == 10:
            deadline = time.monotonic() + 1200
            while not ready.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(arm)
                time.sleep(5)
        hashes[arm] = digest(path)
        if epoch == 10:
            assert hashes[arm] == read(ready)["sha256"]
        m = ev.load(arm, epoch)
        for kind in ["cem"] if arm == "A" else ["cem", "direct", "shifted_direct"]:
            for j in range(0, 111, 4):
                if epoch == 8:
                    if j != 0:
                        continue
                elif j < FIRST_REMOTE or j // 4 % 4 != index:
                    continue
                name = f"{kind}-{arm}-carry-{j:03}"
                shard = out / f"{name}-{index}.json"
                spec = dict(
                    arm=arm,
                    epoch=epoch,
                    weights=hashes[arm],
                    kind=kind,
                    offset=j,
                    device=index,
                    gpu=torch.cuda.get_device_name(),
                    code=digest(Path(__file__)),
                    native=sig["../stateful_cuda/build/x070.so"],
                    cases=digest(DATA / "tasks.json"),
                    ranking=digest(DATA / "ranking.npz"),
                )
                if shard.exists():
                    assert read(shard)["spec"] == spec
                    continue
                start = time.monotonic()
                with patch.object(
                    ev.protocol,
                    "pixels",
                    ev.shifted_pixels if kind == "shifted_direct" else ev.pixels,
                ):
                    row = ev.control(
                        m,
                        "carry",
                        d,
                        tasks[j : j + 4],
                        "cem" if kind == "cem" else "direct",
                        4001 + j,
                        *([u[j : j + 4], true[j : j + 4]] if kind == "cem" else []),
                    )
                assert len(row["noise"]) == (10 if kind == "cem" else 0)
                assert [r["index"] for r in row["rows"]] == [t["index"] for t in tasks[j : j + 4]]
                elapsed = time.monotonic() - start
                writejson(shard, dict(spec=spec, result=row, seconds=elapsed))
                print(name, round(elapsed, 3), flush=True)
        del m
    writejson(out / f"done-{index}.json", dict(weights=hashes, index=index, epoch=epoch))


if __name__ == "__main__":
    slot, epoch = map(int, sys.argv[1:])
    assert epoch in (8, 10)
    with lease(slot):
        run(slot, epoch)
