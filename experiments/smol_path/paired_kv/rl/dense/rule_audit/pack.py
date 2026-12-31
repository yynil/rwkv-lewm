"""Read-only bounded stream of verified non-image arrays from completed training batches."""

import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np


def checked(file, sha, keys):
    data = file.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, file
    with np.load(io.BytesIO(data), allow_pickle=False) as datafile:
        return {k: datafile[k] for k in keys}


def emit(tar, key, d):
    buf = io.BytesIO()
    np.savez_compressed(buf, **d)
    ti = tarfile.TarInfo(key + ".npz")
    ti.mode = 0o600
    ti.size = buf.tell()
    buf.seek(0)
    tar.addfile(ti, buf)


def main(root, arms, rate):
    t0 = time.monotonic()
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        for z in arms:
            arm, first, last = z.split(":")
            first, last = int(first), int(last)
            location = {
                "FPO": "rl3",
                "B": "rl6/B",
                "C": "rl6/C",
                "g80": "rl4/g80",
                "g50": "rl4/g50",
                "D": "rl6/D",
            }[arm]
            stage = root / location
            for run in ("D-1000", "Drep-1000", "D-2000", "Drep-2000"):
                table = stage / run
                assert (table / "complete.json").exists() or json.load(
                    (table / "status.json").open()
                )["saved"] >= last
                rows = json.load((table / "curve.json").open())
                spec = json.load((table / "spec.json").open())
                assert (
                    spec["parent_step"] == 40000
                    and spec["interval"] == 8
                    and spec["horizon"] == 300
                )
                for j in range(first, last + 1):
                    start = time.monotonic()
                    for p in (
                        root / "STOP",
                        stage / "STOP",
                        root / "rl_v6" / "STOP",
                        root.parent / "HOLD",
                    ):
                        if p.exists():
                            raise SystemExit("pause")
                    row = rows[j - 1]
                    assert row["step"] == j
                    f = stage / "training" / run / f"round-{j:05}.npz"
                    tr = checked(
                        f,
                        row["trajectory_sha"],
                        [
                            "state",
                            "action",
                            "lengths",
                            "seeds",
                            "hit",
                            "round",
                            "seed",
                            "method",
                            "commands",
                            "recovered",
                            "sampled",
                            "action_scale",
                            "action_offset",
                        ],
                    )
                    assert not tr["recovered"] and str(tr["commands"]) == row["commands"]
                    assert (str(tr["method"]), int(tr["seed"]), int(tr["round"])) == (
                        spec["method"],
                        spec["seed"],
                        j,
                    )
                    keys = ["count", "binary", "reward", "baseline", "trajectory_sha"]
                    keys += (
                        "win_weight archive_weight archive_sha"
                        if arm in ["B", "C"]
                        else "advantage pre_update value_target"
                    ).split()
                    c = f.with_suffix(".credit.npz")
                    cr = checked(c, row["credit_sha"], keys)
                    assert str(cr["trajectory_sha"]) == row["trajectory_sha"]
                    if arm in ("B", "C"):
                        assert str(cr["archive_sha"]) == row["archive_sha"]
                    n = tr["lengths"]
                    np.testing.assert_array_equal(n, cr["count"].sum(0))
                    np.testing.assert_array_equal(
                        tr["seeds"],
                        8000000 + spec["seed"] * 1000 + (j - 1) * 8 + np.arange(32) // 4,
                    )
                    assert tr["hit"].sum() == row["train"]["successes"]
                    assert tr["state"].shape == (int(n.sum()) + 32, 14)
                    act = tr.pop("sampled") * tr.pop("action_scale") + tr.pop("action_offset")
                    valid = np.arange(8) < cr["count"][..., None]
                    np.testing.assert_array_equal(
                        act.swapaxes(0, 1)[valid.swapaxes(0, 1)], tr["action"]
                    )
                    emit(
                        tar,
                        f"{arm}_{run}_{j:03}",
                        dict(
                            **tr,
                            **cr,
                            scale=json.dumps(spec["scale"]),
                            parent=spec["parent_sha"],
                            arm=arm,
                        ),
                    )
                    if j == first or j % 24 == 0:
                        print(
                            arm,
                            run,
                            j,
                            round(time.monotonic() - t0, 1),
                            file=sys.stderr,
                            flush=True,
                        )
                    if rate > 0:
                        time.sleep(
                            max(
                                0,
                                f.stat().st_size / 1e6 / rate - (time.monotonic() - start),
                            )
                        )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[3:], float(sys.argv[2]))
