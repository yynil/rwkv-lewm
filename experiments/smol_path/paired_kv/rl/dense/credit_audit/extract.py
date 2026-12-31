"""Prepare an isolated private workspace from immutable training receipts. Run on a snapshot."""

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np


def checked(file, expected, fields):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Digest mismatch in {file.name}")
    with np.load(io.BytesIO(data), allow_pickle=False) as x:
        return {k: x[k] for k in fields.split()}


def extract(root, work):
    os.umask(0o077)
    if work.exists():
        raise FileExistsError("Use a new private directory")
    work.mkdir()
    for n in ("events", "actions", "eval", "branches", "report"):
        (work / n).mkdir()
    for name in ("D-1000", "Drep-1000", "D-2000", "Drep-2000"):
        p = root / name
        target = work / "live" / name
        target.mkdir(parents=True)
        for f in ("curve.json", "spec.json", "eval-00024.json", "eval-00048.json"):
            (target / f).write_bytes((p / f).read_bytes())
        meta = json.loads((target / "curve.json").read_bytes())
        if len(meta) < 56:
            raise ValueError("Missing rounds")
        group = work / "parents" / name
        group.mkdir(parents=True)
        (group / "step-00048.pt").symlink_to((p / "step-00048.pt").resolve(strict=True))
        for j in range(1, 57):
            row = meta[j - 1]
            assert row["step"] == j
            f = root / "training" / name / f"round-{j:05}.npz"
            a = "state lengths hit seeds policy_sha commands interval"
            b = "action action_scale action_offset mu sampled"
            v = checked(f, row["trajectory_sha"], a + " " + b if j >= 25 else a)
            credit = checked(
                f.with_suffix(".credit.npz"),
                row["credit_sha"],
                "count binary reward baseline pre_update value_target advantage trajectory_sha",
            )
            assert (
                str(v["commands"]) == row["commands"]
                and str(credit["trajectory_sha"]) == row["trajectory_sha"]
            )
            fn = f"{name}_{j:02}.npz"
            np.savez(work / "events" / fn, **{k: v[k] for k in a.split()}, **credit)
            if j >= 25:
                np.savez(
                    work / "actions" / fn,
                    **{k: v[k] for k in (b + " seeds commands").split()},
                    count=credit["count"],
                    trajectory_sha=credit["trajectory_sha"],
                )
            if j == 49:
                (group / f.name).symlink_to(f.resolve(strict=True))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
