"""Verify complete paired groups on CPU. Never merge a partial group or replace a local result."""

import ctypes
import errno
import json
import os
import shutil
import tempfile
from pathlib import Path

from controllers import FIRST_REMOTE, digest, read
from device import ROOT

BASE = ROOT.parent
RUN = BASE / "ablation/runs/pusht-intent-s3072"
BANK = BASE / "hybrid/runs/pusht-hybrid-s3072/controllers"
REF = BASE / "diagnostics/runs/pusht-frozen-s3072"
RESULT = ROOT / "results"
GPU = "NVIDIA GeForce RTX 4090"


def native():
    return read(BASE / "length/results/remote/cuda-16.json")["spec"]["code"][
        "../stateful_cuda/build/x070.so"
    ]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def weights(epoch):
    return {a: digest(RUN / f"cal-{epoch:02}-{a}.pt") for a in "ABC"}


def verify_control(epoch, folder=None):
    assert epoch in (8, 10)
    test = epoch == 8
    assert test == (folder is None)
    src = RESULT / ("proof-08" if test else "controllers-10")
    ws = weights(epoch)
    tasks = read(BANK / "tasks.json")
    assert len(tasks) == 111
    code = digest(ROOT / "controllers.py")
    ranking = digest(BANK / "ranking.npz")
    cases = digest(BANK / "tasks.json")
    lib = native()
    timing = {}
    for i in range(4):
        assert read(src / f"done-{i}.json") == dict(epoch=epoch, index=i, weights=ws)
    for j in [0] if test else range(FIRST_REMOTE, 111, 4):
        rows = {}
        for i in range(4) if test else [j // 4 % 4]:
            for kind in ("cem", "direct", "shifted_direct"):
                for a in "ABC" if kind == "cem" else "BC":
                    key = f"{kind}-{a}-carry-{j:03}"
                    data = read(src / f"{key}-{i}.json")
                    assert data["spec"] == dict(
                        arm=a,
                        epoch=epoch,
                        weights=ws[a],
                        kind=kind,
                        offset=j,
                        device=i,
                        gpu=GPU,
                        code=code,
                        native=lib,
                        cases=cases,
                        ranking=ranking,
                    )
                    out = data["result"]
                    json.dumps(out, allow_nan=False)
                    assert rows.setdefault((kind, a), out) == out
                    assert [(r["index"], r["family"]) for r in out["rows"]] == [
                        (t["index"], t["family"]) for t in tasks[j : j + 4]
                    ]
                    assert len(out["noise"]) == (10 if kind == "cem" else 0) and all(out["noise"])
                    if kind == "cem":
                        assert out["noise"] == rows["cem", "A"]["noise"]
                    timing[f"{key}-{i}"] = data["seconds"]
                    if not test:
                        save(folder / f"{key}.json", out)
            assert rows["cem", "A"] == rows["cem", "C"]
    if not test:
        shutil.copyfile(BANK / "ranking.npz", folder / "ranking.npz")
        shutil.copyfile(BANK / "tasks.json", folder / "tasks.json")
    return dict(
        epoch=epoch,
        weights=ws,
        native=lib,
        gpu=GPU,
        code=code,
        ranking=ranking,
        cases=cases,
        first_remote=FIRST_REMOTE,
        seconds=timing,
    )


def verify_frozen(epoch, folder=None):
    assert epoch in (8, 10)
    test = epoch == 8
    assert test == (folder is None)
    src = RESULT / f"frozen-{epoch:02}"
    ws = weights(epoch)
    cfg = read(RUN / "config.json")
    spec = read(src / "spec-A.json")
    assert spec["checkpoint"] == ws and spec["config"] == cfg
    assert spec["device"] == "cuda" and spec["epoch"] == epoch and spec["small"] == test
    assert spec["seed"] == 73021 and spec["history"] == spec["future"] == 10
    assert spec["code"] == {
        k: digest(BASE / "ablation" / k)
        for k in ("probes_abc.py", "../diagnostics/frozen.py", "report_abc.py", "env.sh")
    }
    if not test:
        assert spec["split"] == read(REF / "spec.json")["split"]
    done = {}
    for i, a in enumerate("A" if test else "ABC"):
        row = done[a] = read(src / f"done-{a}.json")
        assert row["arm"] == a and row["device"] == (3 if test else i) and row["gpu"] == GPU
        assert row["source"] == digest(ROOT / "freeze.py") and row["native"] == native()
        assert len(row["state_sha256"]) == 64 and row["seconds"] > 0
        assert read(src / f"spec-{a}.json") == spec
        assert row["files"] == {
            k: digest(src / f"{k}-{a}.json") for k in ("spec", "scores", "transfer")
        }
        tr = read(src / f"transfer-{a}.json")
        assert tr["source"] == read(BASE / "data/source.json")["sha"] and tr["val"]["n"] == (
            4 if test else 1862
        )
        if not test:
            prior = read(REF / "transfer-Hybrid.json")
            assert all(tr[k] == prior[k] for k in ("source", "train", "val"))
        for k in ("scores", "transfer", "done"):
            val = read(src / f"{k}-{a}.json")
            if k == "scores":
                assert val["families"] == spec["split"]["val"]["families"]
            if k != "done" and a == "C":
                assert val == read(src / f"{k}-A.json")
            if not test:
                save(folder / f"{k}-{a}.json", val)
    if not test:
        save(folder / "spec.json", spec)
    return done


def install(name, verify):
    target = RUN / name
    if target.exists():
        return False
    with tempfile.TemporaryDirectory(dir=RESULT) as temp:
        stage = Path(temp) / name
        stage.mkdir()
        record = verify(10, stage)
        save(stage / "execution.json", record)
        # Linux RENAME_NOREPLACE closes the race with the original evaluator's mkdir.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(target), 1):
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                return False
            raise OSError(error, os.strerror(error))
        return True


if __name__ == "__main__":
    assert __debug__
    proof = verify_control(8)
    frozen = verify_frozen(8)
    save(RESULT / "accepted.json", dict(control=proof, frozen=frozen))
    print("cross-device result equality, CEM noise, A/C equality and frozen transfer passed")
