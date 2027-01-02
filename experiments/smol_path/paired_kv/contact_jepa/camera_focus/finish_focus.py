"""Post-hoc readout check. Never send measured or reconstructed overlaps to the actor."""

from pathlib import Path
import argparse
import json
from unittest.mock import patch

import numpy as np
import torch
import paired
from bank import atomic_json
from camera_focus import settings
from focus_bench import Eye


def check(root, previous, out):
    eye = Eye()
    poses = []
    rows = []
    original = paired.run

    class Tap:
        def __init__(self, conn):
            self.conn = conn

        def send(self, msg):
            self.conn.send(msg)

        def recv(self):
            move, pose = self.conn.recv()
            poses.append(pose.copy())
            return move, pose

    def probe(conn, first, n, mode):
        result, e = original(Tap(conn), first, n, mode)
        rows.extend(result)
        return result, e

    with (
        patch.object(paired, "run", probe),
        patch.object(paired, "eyes", settings),
        patch.object(paired, "observe", eye.frame),
    ):
        paired.main(root, out, 500, 56000000, ["clear_one"], "late")
    ref = json.loads((previous / "clear_one.json").read_text())
    got = json.loads((out / "clear_one.json").read_text())
    for k, v in got.items():
        if k == "elapsed":
            continue
        if k == "failures":
            for a, b in zip(v, ref[k], strict=True):
                assert a["seed"] == b["seed"] and abs(a["peak"] - b["peak"]) < 1e-12
        elif k == "peak":
            assert abs(v - ref[k]) < 1e-12
        else:
            assert v == ref[k], k
    tr = eye.log["clear"]["trace"]
    assert all(np.shape(v) == (len(y[0]), 6) for v, y in zip(poses, tr, strict=True))
    ids = np.concatenate([r[0] for r in tr])
    s = torch.cat([r[1] for r in tr]).cpu().numpy().astype(float)
    x, y, a, b = np.concatenate(poses).astype(float)[:, :4].T
    phi = np.arctan2(b, a)
    recon = np.stack([x + 45 * np.sin(phi), y - 45 * np.cos(phi), phi], 1)
    ok, steps = np.asarray(rows, int)[:, :2].T
    assert np.array_equal(np.bincount(ids), steps)
    lost = np.flatnonzero(ok == 0)
    assert np.all(steps[lost] == 300)
    # Use the exact same collision shapes and goal as the scoring environment.
    from gym_pusht.envs.pusht import pymunk_to_shapely
    import gymnasium as gym

    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    env.reset(seed=56000000)
    sim = env.unwrapped

    def poly(pose):
        return pymunk_to_shapely(sim.get_goal_pose_body(pose), sim.block.shapes)

    target = poly(sim.goal_pose)

    def score(p):
        return target.intersection(poly(p)).area / target.area

    for j in range(50):
        _, info = env.reset(seed=56000000 + j)
        assert abs(score(info["block_pose"]) - sim._get_coverage()) < 1e-8
    ans = dict(model=ref["model"], n=len(ok), first=ref["first"], timeouts=len(lost))
    if len(lost):
        tail = np.stack([np.flatnonzero(ids == i)[-20:] for i in lost])
        measured, estimated = [
            np.array([score(p) for p in z[tail.ravel()]]).reshape(tail.shape)
            for z in (s[:, :3], recon)
        ]
        assert (measured <= 0.95001).all()
        ans.update(
            true_mean_last20=float(measured.mean()),
            inferred_mean_last20=float(estimated.mean()),
            inferred_pass_last=int((estimated[:, -1] > 0.95).sum()),
            inferred_pass_any20=int((estimated > 0.95).any(1).sum()),
            inferred_pass_all20=int((estimated > 0.95).all(1).sum()),
            true_max_last20=float(measured.max()),
        )
    env.close()
    atomic_json(out / "diagnostic.json", ans)
    print(ans, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "previous", "out"):
        p.add_argument(key, type=Path)
    check(**vars(p.parse_args()))
