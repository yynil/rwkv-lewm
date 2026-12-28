"""Run only as the locked child of gate.py."""
# ruff: noqa: E402 -- refuse a manual launch before loading any CUDA libraries.

import json
import os
import subprocess
import sys
import time


def guard():
    if (
        not __debug__
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
        or "INTACT_LOCK" not in os.environ
    ):
        raise RuntimeError("launch through gate.py")
    import gate

    assert os.path.samefile(int(os.environ["INTACT_LOCK"]), gate.ROOT / "logs/service.lock")
    reason = gate.ready()
    if reason:
        raise RuntimeError(reason)


if __name__ == "__main__":
    guard()

import evaluation
import torch
from accept_four import test_replay
from episodes import BATCH, order
from intact_models import EPOCHS, ROOT, RUN, Four, signature
from pair import writejson
from push_data import Push
from train_episodes import loader, reconcile


def plot():
    subprocess.run(
        [ROOT.parent / ".plotenv/bin/python", ROOT / "dashboard.py"],
        check=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )


def training(ds, p):
    log = RUN / "train.jsonl"
    last = RUN / "last.pt"
    n = (len(ds.episodes["train"]) + BATCH - 1) // BATCH
    assert n == 117

    def checkpoint(epoch, batch):
        progress = dict(epoch=epoch, next_batch=batch, step=(epoch - 1) * n + batch)
        p.save(last, progress)
        writejson(RUN / "progress.json", progress)
        return progress

    if last.exists():
        cursor = p.restore(last)
    else:
        if any(item.name != "last.pt.tmp" for item in RUN.iterdir()):
            raise RuntimeError("missing checkpoint in nonempty run")
        cursor = checkpoint(1, 0)
    writejson(RUN / "config.json", p.spec)
    writejson(RUN / "progress.json", cursor)
    step = cursor["step"]
    assert 1 <= cursor["epoch"] <= EPOCHS + 1 and 0 <= cursor["next_batch"] <= n
    assert step == (cursor["epoch"] - 1) * n + cursor["next_batch"] <= EPOCHS * n
    reconcile(log, step)
    print("cursor", cursor)
    with log.open("a", buffering=1) as f:
        for epoch in range(cursor["epoch"], EPOCHS + 1):
            skip = cursor["next_batch"] if epoch == cursor["epoch"] else 0
            start = time.monotonic()
            for j, raw in enumerate(loader(ds, order(ds, epoch), skip), skip + 1):
                assert step == (epoch - 1) * n + j - 1 and j <= n
                rows = p.step(raw, check=j == 1, initial=step == 0)
                step += 1
                row = dict(
                    epoch=epoch,
                    batch=j,
                    step=step,
                    episodes=raw.ids.tolist(),
                    counts=raw.counts,
                    frames=len(raw.pixels),
                    transitions=len(raw.actions),
                    seconds=time.monotonic() - start,
                    arms=rows,
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    time.ctime(),
                    epoch,
                    j,
                    step,
                    round(row["seconds"], 2),
                    {a: round(v["pred"], 6) for a, v in rows.items()},
                )
                if j in (1, 2, n) or j % 10 == 0 or step == cursor["step"] + 1:
                    f.flush()
                    os.fsync(f.fileno())
                    checkpoint(epoch, j)
                    if j == 2 or j % 10 == 0:
                        plot()
                start = time.monotonic()
            assert step == n * epoch
            dest = RUN / f"epoch-{epoch:02}.pt"
            if not dest.exists():
                os.link(last, dest)
            assert dest.samefile(last)
            for m in p.models:
                assert torch.stack([torch.isfinite(v).all() for v in m.parameters()]).all()
            with torch.random.fork_rng(devices=[0]):
                evaluation.validate(ds, p, epoch)
            plot()
            checkpoint(epoch + 1, 0)
    assert step == n * EPOCHS
    writejson(RUN / "train_complete.json", dict(steps=step, epochs=EPOCHS, wall=time.time()))


def main(stage):
    torch.set_num_threads(1)
    sig = signature()
    cpu = evaluation.read(ROOT / "results/cpu.json")
    assert cpu["code"] == sig and cpu["device"] == "cpu"
    path = ROOT / "results/gpu.json"
    assert (
        torch.cuda.get_device_capability() == (8, 6) and "3090 Ti" in torch.cuda.get_device_name()
    )
    if stage == "preflight":
        if not path.exists() or evaluation.read(path)["code"] != sig:
            out = test_replay("cuda")
            assert out["code"] == sig
            writejson(path, out)
        print("GPU acceptance complete")
        return
    gpu = evaluation.read(path)
    assert stage == "train_eval" and gpu["device"] == "cuda" and gpu["code"] == sig
    if not (RUN / "last.pt").is_file() or not (RUN / "migration.json").is_file():
        raise RuntimeError("four-arm continuation requires a migrated checkpoint")
    ds = Push()
    training(ds, Four(ds, "cuda"))
    torch.cuda.empty_cache()
    evaluation.final(ds)
    plot()
    writejson(
        RUN / "complete.json",
        dict(**evaluation.read(RUN / "controllers.json"), epochs=EPOCHS, wall=time.time()),
    )


if __name__ == "__main__":
    main(sys.argv[1])
