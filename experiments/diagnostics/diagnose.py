"""Run only as the locked child of gate.py."""
# ruff: noqa: E402 -- refuse a manual launch before loading any CUDA libraries.

import os
import subprocess
import sys
import time


def guard():
    if (
        not __debug__
        or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
        or "DIAG_LOCK" not in os.environ
    ):
        raise RuntimeError("launch through gate.py")
    import gate

    assert os.path.samefile(int(os.environ["DIAG_LOCK"]), gate.ROOT / "logs/service.lock")
    reason = gate.ready()
    if reason:
        raise RuntimeError(reason)


if __name__ == "__main__":
    guard()

import hashlib
import numpy as np
import torch
import frozen as f
from gate import ARMS, OLD, RUN, ROOT, read
from hybrid_models import signature
from pair import writejson, atomic
from push_data import Push


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_part(path, compute):
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return dict(data)
    data = compute()
    atomic(path, lambda file: np.savez(file, **data))
    return data


@torch.no_grad()
def run(out, dev, epoch, small):
    assert dev == "cuda" or (
        small and dev == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(f.SEED)
    cfg = read(OLD / "config.json")
    d = Push()
    assert cfg["data"] == d.info and cfg["code"] == signature() and cfg["arms"] == list(ARMS)
    assert cfg["stride"] == f.S and cfg["epochs"] == 10 and not cfg["truncated"]
    frames, anchors, donor, stats = f.select(d, small)
    if not small:
        assert stats["train"]["n"] == 93425 and stats["val"]["n"] == 24139
        assert len(stats["val"]["families"]) == 29
    out.mkdir(exist_ok=True, parents=True)
    files = {a: OLD / f"cal-{epoch:02}-{a}.pt" for a in ARMS}
    spec = dict(
        small=small,
        device=dev,
        epoch=epoch,
        config=cfg,
        split=stats,
        seed=f.SEED,
        history=f.P,
        future=f.F,
        checkpoint={k: sha(p) for k, p in files.items()},
        code={k: sha(ROOT / k) for k in ("diagnose.py", "frozen.py", "report.py", "env.sh")},
    )
    if (out / "spec.json").exists():
        assert read(out / "spec.json") == spec, "Incompatible diagnostic results"
    else:
        assert not list(out.glob("*.npz")) and not list(out.glob("scores-*.json"))
        writejson(out / "spec.json", spec)

    def progress(stage, **kw):
        row = dict(arm=arm, stage=stage, updated=time.time(), **kw)
        if dev == "cuda":
            row["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20)
        print(time.ctime(), row, flush=True)
        writejson(out / "progress.json", row)

    for arm in ARMS:
        if (out / f"done-{arm}.json").exists():
            assert (out / f"scores-{arm}.json").is_file() and (
                out / f"transfer-{arm}.json"
            ).is_file()
            continue
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        progress("load")
        m = f.load_model(files[arm], arm, dev)
        before = f.fingerprint(m)
        if small:
            f.check_causality(m, d, arm, frames["val"], anchors["val"], donor, dev)
        encoded, hist = {}, {}
        for k in f.SPLITS:

            def enc(m=m, k=k):
                return dict(
                    hz=f.encode(
                        m, d.frames, frames[k], dev, lambda **kw: progress("images_" + k, **kw)
                    )
                )

            hz = encoded[k] = save_part(out / f"images-{arm}-{k}.npz", enc)["hz"]

            def collect(m=m, k=k, hz=hz):
                history, pred = f.collect(
                    m,
                    d,
                    arm,
                    frames[k],
                    hz[1],
                    anchors[k],
                    donor if k == "val" else None,
                    dev,
                    lambda **kw: progress("dynamics_" + k, **kw),
                )
                return {**history, **{"future_" + key: x for key, x in pred.items()}}

            values = save_part(out / f"dynamics-{arm}-{k}.npz", collect)
            assert all(np.isfinite(v).all() for v in values.values())
            hist[k] = {key: x for key, x in values.items() if not key.startswith("future_")}
        preds = {key[7:]: v for key, v in values.items() if key.startswith("future_")}
        progress("scoring")
        result = f.score(d, frames, anchors, encoded, hist, preds)
        assert result["families"] == stats["val"]["families"]
        writejson(out / f"scores-{arm}.json", result)
        del encoded, hist, preds, values, hz
        progress("TwoRoom")
        transfer = f.transfer(m, dev, small, lambda **kw: progress("TwoRoom", **kw))
        writejson(out / f"transfer-{arm}.json", transfer)
        assert before == f.fingerprint(m) and sha(files[arm]) == spec["checkpoint"][arm]
        del m
        elapsed = time.monotonic() - start
        writejson(out / f"done-{arm}.json", dict(state_sha256=before, seconds=elapsed))
        progress("arm_done", seconds=elapsed)
    progress("report")
    subprocess.run(
        [ROOT.parent / ".plotenv/bin/python", "-B", ROOT / "report.py", out],
        check=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert (out / "curves.png").stat().st_size and (out / "paired.csv").stat().st_size
    progress("complete")
    writejson(
        out / "complete.json",
        dict(
            epoch=epoch,
            small=small,
            device=dev,
            arms=ARMS,
            wall=time.time(),
            spec=sha(out / "spec.json"),
        ),
    )


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ("preflight", "evaluate")
    assert (
        torch.cuda.get_device_capability() == (8, 6) and "3090 Ti" in torch.cuda.get_device_name()
    )
    pre = RUN.parent / "gpu-smoke"
    if sys.argv[1] == "preflight":
        run(pre, "cuda", 10, True)
    else:
        assert read(pre / "complete.json")["spec"] == sha(pre / "spec.json")
        run(RUN, "cuda", 10, False)
