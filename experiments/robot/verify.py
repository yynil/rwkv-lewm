"""Verify seed isolation, checkpoint identity, counts, and single-scene recordings."""

import hashlib
import json

import numpy as np
from world import ROOT, TASKS, TEST, TRAIN, create, reset

for task in TASKS:
    d = np.load(ROOT / "results" / f"{task}-demo.npz")
    assert list(d["seeds"]) == list(TRAIN)
    initial = d["obs"][np.cumsum(d["lengths"]) - d["lengths"]]
    env = create(task)
    try:
        test = np.stack([reset(env, seed) for seed in TEST])
    finally:
        env.close()
    info = json.loads((ROOT / f"results/{task}-test.json").read_text())
    assert list(info["test_seeds"]) == list(TEST)
    assert hashlib.sha256(test.tobytes()).hexdigest() == info["initial_hash"]
    layout = np.concatenate([initial, test])[:, [4, 5, 6, 11, 12, 13, -3, -2, -1]]
    assert len(np.unique(layout.round(6), axis=0)) == len(layout)
    assert len(info["runs"]) == 8
    for k, rows in info["runs"].items():
        assert [r["seed"] for r in rows] == list(TEST)
        assert all(0 < r["steps"] <= info["limit"] and np.isfinite(r["reward"]) for r in rows)
        if k in ("0", "48", "expert"):
            with np.load(ROOT / f"frames/{task}-{TEST[0]}-{k}.npz") as video:
                np.testing.assert_allclose(video["initial"], test[0], atol=1e-6)
                assert bool(video["success"]) == rows[0]["success"]
                assert len(video["actions"]) == rows[0]["steps"]
    print(
        task,
        len(layout),
        "distinct layouts, exact paired test starts and matching rendered outcomes",
    )
cam = json.loads((ROOT / "results/camera.json").read_text())
assert [x["seed"] for x in cam] == list(TEST)
with np.load(ROOT / "results/camera-corpus.npz") as data:
    assert list(data["seeds"]) == list(TRAIN)
with np.load(ROOT / f"frames/push-v3-{TEST[0]}-vision.npz") as video:
    assert len(video["actions"]) == cam[0]["steps"] and bool(video["success"]) == cam[0]["success"]
print("camera evaluation", sum(x["success"] for x in cam), len(cam))
