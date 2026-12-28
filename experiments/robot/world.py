"""LeRobot Meta-World, 4D action. Offline and fast rollouts skip pixel rendering only."""

import json
import os
import time
from pathlib import Path

import numpy as np
from lerobot.sim.integrations.metaworld import MetaworldEnv

ROOT = Path(__file__).resolve().parent
TASKS = ["reach-v3", "push-v3", "pick-place-v3", "stick-push-v3"]
TEST = tuple(range(27000, 27020))
VAL = tuple(range(26000, 26008))
TRAIN = tuple(range(25000, 25064))
assert len(set(TRAIN + TEST + VAL)) == sum(map(len, (TRAIN, TEST, VAL)))


def budget(task):
    return 200 if task == "stick-push-v3" else 150


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def create(task):
    assert task in TASKS
    wrapper = MetaworldEnv(task, obs_type="pixels_agent_pos")
    wrapper._ensure_env()
    return wrapper


def reset(w, seed):
    w._env.seed(int(seed))
    s, _ = w._env.reset(seed=int(seed))
    assert s.shape == (39,)
    return s


def demo(task):
    path = ROOT / "results" / f"{task}-demo.npz"
    if path.exists():
        return
    start = time.monotonic()
    w = create(task)
    S = []
    U = []
    Y = []
    L = []
    OK = []
    for j, seed in enumerate(TRAIN):
        rng = np.random.default_rng(seed)
        s = reset(w, seed)
        prev = np.zeros(4, "f")
        for k in range(budget(task)):
            a = w.expert_policy.get_action(s.copy()).clip(-1, 1)
            u = (a + rng.normal(0, [0, 0.03, 0.08, 0.15][j % 4], 4)).clip(-1, 1).astype("f")
            S.append(s.copy())
            U.append(prev.copy())
            Y.append(a.copy())
            s, _, done, cut, info = w._env.step(u)
            prev = u
            if done or cut or info["success"]:
                break
        L.append(k + 1)
        OK.append(bool(info["success"]))
        if j % 16 == 15:
            print(task, j + 1, sum(OK), sum(L), round(time.monotonic() - start, 1))
    w.close()
    assert sum(L) == len(S) and np.isfinite(S).all()
    with path.with_suffix(".tmp").open("wb") as h:
        np.savez(
            h,
            obs=np.asarray(S, "f"),
            prev=np.asarray(U, "f"),
            label=np.asarray(Y, "f"),
            lengths=L,
            success=OK,
            seeds=TRAIN,
        )
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    for task in TASKS:
        demo(task)
