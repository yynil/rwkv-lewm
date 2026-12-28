"""Train three arms under one atomic, resumable transaction per paired batch."""

# ruff: noqa: E402
# Verify queue ownership and device idleness before importing PyTorch.
if __name__ == "__main__":
    import gate_long

    gate_long.guard()

import gc
import json
import os
import time
import tempfile
import torch
import numpy as np
from curriculum import BANK, ROOT, RUN, LENGTHS, STEPS, Three, hm, schedule, make_batch, read, sha
from pair import writejson
from train_episodes import reconcile
from windows import digest
from push_data import Push
from assess import validate, final
from bank import tasks


def verify(d):
    receipt = read(BANK / "complete.json")
    spec = read(BANK / "spec.json")
    assert spec["data"] == d.info and sha(BANK / "spec.json") == receipt["spec"]
    manifests = {}
    hashes = set()
    for split in ("train", "test"):
        manifest = BANK / split / "manifest.json"
        assert receipt[split] == sha(manifest)
        rows = manifests[split] = read(manifest)
        expected = tasks(d, split)
        assert spec["jobs"][split] == expected
        for row, task in zip(rows, expected, strict=True):
            assert all(row[k] == v for k, v in task.items())
            assert row["contacts"] and row["travel"] >= 80
            assert (
                row["action_hash"] not in hashes and sha(BANK / split / row["file"]) == row["sha"]
            )
            hashes.add(row["action_hash"])
    assert not {r["family"] for r in manifests["train"]} & {r["family"] for r in manifests["test"]}
    return manifests


def hashes(pair):
    return [
        digest(torch.cat([p.detach().cpu().flatten() for p in m.parameters()]).numpy())
        for m in pair.models
    ]


def preflight(d, manifest, stamp):
    dest = ROOT / "results/cuda.json"
    p = Three(d, "cuda", stamp)
    if dest.exists() and read(dest)["spec"] == p.spec:
        return
    sample = make_batch(d, manifest, np.array([0, 256, 512, 768]), 64, 0)
    print("Checking paired CUDA replay", flush=True)
    p.step(sample, True, True)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as td:
        f = ROOT / td / "last.pt"
        p.save(f, dict(step=1))
        ref = p.step(sample, True)
        weights = hashes(p)
        assert p.restore(f) == dict(step=1)
        trial = p.step(sample, True)
        assert hashes(p) == weights
        for name, row in ref.items():
            for k, v in row.items():
                if k not in ("wall_s", "peak_MiB", "reserved_MiB"):
                    assert trial[name][k] == v, (name, k)
    # Largest prefix, production batch and every action loss. Discard all preflight weights.
    print("Replay passed, checking full 128 x 256 batch", flush=True)
    ids, _ = next(schedule(10))
    raw = make_batch(d, manifest, ids, 256, 192)
    metrics = p.step(raw, check=True)
    writejson(dest, dict(spec=p.spec, replay=True, rows=metrics))
    print("GPU preflight 128 x 256", metrics, flush=True)


def checkpoint(p, epoch, j, step):
    state = dict(epoch=epoch, next_batch=j, step=step)
    p.save(RUN / "last.pt", state)
    writejson(RUN / "progress.json", state)


def plan():
    return [(e, t, list(schedule(e))) for e, t in enumerate(LENGTHS, 1)]


def audit(log, step):
    with log.open() as f:
        index = 0
        for e, t, batches in plan():
            for j, (ids, anchor) in enumerate(batches, 1):
                if index == step:
                    return
                r = json.loads(f.readline())
                index += 1
                assert (r["step"], r["epoch"], r["length"], r["batch"], r["anchor"]) == (
                    index,
                    e,
                    t,
                    j,
                    anchor,
                )
                assert r["ids"] == ids.tolist() and list(r["arms"]) == list(hm.ARMS)
                assert r["transitions"] == len(ids) * t
        assert index == step == STEPS and not f.read()


def training(d, manifest, stamp):
    p = Three(d, "cuda", stamp)
    RUN.mkdir(parents=True, exist_ok=True)
    last = RUN / "last.pt"
    log = RUN / "train.jsonl"
    if not last.exists():
        assert not any(q.name != "last.pt.tmp" for q in RUN.iterdir())
        checkpoint(p, 1, 0, 0)
    cursor = p.restore(last)
    writejson(RUN / "config.json", p.spec)
    writejson(RUN / "progress.json", cursor)
    step = cursor["step"]
    reconcile(log, step)
    audit(log, step)
    stages = plan()
    assert 1 <= cursor["epoch"] <= 11
    assert (
        0
        <= cursor["next_batch"]
        <= (len(stages[cursor["epoch"] - 1][2]) if cursor["epoch"] <= 10 else 0)
    )
    assert sum(len(b) for e, t, b in stages if e < cursor["epoch"]) + cursor["next_batch"] == step
    print("Resuming", cursor, flush=True)
    with log.open("a", buffering=1) as file:
        for epoch, t, batches in stages:
            if epoch < cursor["epoch"]:
                continue
            offset = cursor["next_batch"] if epoch == cursor["epoch"] else 0
            for j, (ids, anchor) in enumerate(batches[offset:], offset + 1):
                start = time.monotonic()
                raw = make_batch(d, manifest, ids, t, anchor)
                metrics = p.step(raw, check=j == 1, initial=step == 0)
                step += 1
                result = dict(
                    epoch=epoch,
                    length=t,
                    batch=j,
                    step=step,
                    ids=ids.tolist(),
                    anchor=anchor,
                    transitions=t * len(ids),
                    frames=len(raw.pixels),
                    actions=digest(raw.actions.numpy()),
                    arms=metrics,
                    seconds=time.monotonic() - start,
                )
                del raw
                file.write(json.dumps(result, allow_nan=False) + "\n")
                file.flush()
                os.fsync(file.fileno())
                checkpoint(p, epoch, j, step)
                print(
                    time.ctime(),
                    epoch,
                    t,
                    j,
                    step,
                    round(result["seconds"], 2),
                    {a: round(row["pred"], 6) for a, row in metrics.items()},
                    flush=True,
                )
            with torch.random.fork_rng(devices=[0]):
                validate(d, p, epoch, manifest)
            checkpoint(p, epoch + 1, 0, step)
    assert step == STEPS
    audit(log, step)
    writejson(RUN / "train_complete.json", dict(steps=step, epochs=len(stages), log=sha(log)))


def main():
    from gate_long import PARALLEL
    name, capability = ("RTX 4090", (8, 9)) if PARALLEL else ("3090 Ti", (8, 6))
    assert __debug__ and torch.cuda.get_device_capability() == capability
    assert torch.cuda.device_count() == 1 and name in torch.cuda.get_device_name()
    print("Verified device", torch.cuda.get_device_name(), capability, flush=True)
    torch.set_num_threads(1)
    d = Push()
    manifests = verify(d)
    stamp = sha(BANK / "complete.json")
    preflight(d, manifests["train"], stamp)
    gc.collect()
    torch.cuda.empty_cache()
    training(d, manifests["train"], stamp)
    gc.collect()
    torch.cuda.empty_cache()
    final(d, manifests)


if __name__ == "__main__":
    main()
