"""Replay a focus cycle. Bin observations and the last action by optical blur."""

from pathlib import Path
import argparse
import json
from unittest.mock import patch
import torch
import numpy as np
import paired
from focus_bench import Eye
from camera_focus import spread, settings
from bank import atomic_json


def study(root, previous, out):
    eye = Eye()
    samples = []
    records = []
    original = paired.run

    def probe(conn, first, n, mode):
        rows, e = original(conn, first, n, mode)
        records.extend(rows)
        samples.append(e)
        return rows, e

    with (
        patch.object(paired, "run", probe),
        patch.object(paired, "eyes", settings),
        patch.object(paired, "observe", eye.frame),
    ):
        paired.main(root, out, 500, 56000000, ["hunting_one"], "late")
    ref = json.loads((previous / "hunting_one.json").read_text())
    rerun = json.loads((out / "hunting_one.json").read_text())
    for k in (
        "n",
        "first",
        "model",
        "failures",
        "success",
        "reach90",
        "mean_steps",
        "peak",
        "pose_mae",
    ):
        if k == "failures":
            for a, b in zip(ref[k], rerun[k], strict=True):
                assert a["seed"] == b["seed"] and abs(a["peak"] - b["peak"]) < 1e-12
        elif k == "peak":
            assert abs(ref[k] - rerun[k]) < 1e-12
        else:
            assert ref[k] == rerun[k], k
    tr = eye.log["hunting"]["trace"]
    ids = np.concatenate([r[0] for r in tr])
    s, cam = [torch.cat([r[k] for r in tr]) for k in (1, 2)]
    t = torch.stack(
        (
            s[:, 0] - 45 * s[:, 2].sin(),
            s[:, 1] + 45 * s[:, 2].cos(),
            torch.full_like(s[:, 0], 10),
        ),
        1,
    )
    hand = torch.cat((s[:, 3:], torch.full_like(s[:, :1], 16)), 1)
    radii = torch.stack((spread(t, cam), spread(hand, cam)), 1).cpu().numpy()
    # Mark only actions leading to an actual success on that very step.
    won, steps, *_ = np.asarray(records).T
    assert np.array_equal(np.bincount(ids), steps)
    last = np.full(len(steps), -1)
    np.maximum.at(last, ids, np.arange(len(ids)))
    assert last.min() >= 0
    finish = np.zeros(len(ids), dtype=bool)
    finish[last[won > 0]] = True
    errors = np.concatenate(samples)
    assert len(ids) == len(errors) == len(finish)
    groups = {
        "both_below_one": radii.max(1) < 1,
        "both_at_least_two": radii.min(1) >= 2,
    }
    groups["other"] = ~(groups["both_below_one"] | groups["both_at_least_two"])
    ans = dict(
        n=len(won),
        model=ref["model"],
        success=ref["success"],
        frames=len(ids),
        groups={},
    )
    for name, p in groups.items():
        ans["groups"][name] = dict(
            frames=int(p.sum()),
            success_steps=int(finish[p].sum()),
            pose_mae=errors[p].mean(0).tolist(),
            episodes_with_frame=len(np.unique(ids[p])),
        )
    assert sum(v["success_steps"] for v in ans["groups"].values()) == ref["success"]
    print(ans, flush=True)
    atomic_json(out / "phase.json", ans)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "previous", "out"):
        p.add_argument(name, type=Path)
    study(**vars(p.parse_args()))
