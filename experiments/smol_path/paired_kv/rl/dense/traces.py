"""Private, lossless PushT rollouts. Only valid frames and commands are packed.

State columns are block x/y/angle, pusher x/y, goal x/y/angle, coverage,
pusher vx/vy, block vx/vy/omega. Angles are unwrapped radians. Each episode
has one more state than command. Reset is frame zero. Never unpickle input.
"""

import os
import tempfile
from pathlib import Path

import numpy as np


def save_once(path, **data):
    """Publish without replacement. A divergent retry cannot replace earlier evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if any(np.asarray(v).dtype.hasobject for v in data.values()):
        raise TypeError("No pickles in trajectory archives")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            np.savez_compressed(tmp, **data)
            tmp.flush()
            os.fsync(tmp.fileno())
            with np.load(pending, allow_pickle=False) as check:
                if set(check.files) != set(data):
                    raise ValueError("Missing archive fields")
                for k, v in data.items():
                    if not np.array_equal(check[k], v):
                        raise ValueError(f"Archive readback mismatch {k}")
            try:
                os.link(pending, path)
            except FileExistsError:
                with np.load(path, allow_pickle=False) as prior:
                    if set(prior.files) != set(data) or any(
                        not np.array_equal(prior[k], v) for k, v in data.items()
                    ):
                        raise FileExistsError(f"Divergent trajectory already exists at {path}")
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            pending.unlink(missing_ok=True)


def state_row(env, info, coverage):
    body = env.unwrapped.block
    return np.concatenate(
        (
            info["block_pose"],
            info["pos_agent"],
            info["goal_pose"],
            [coverage],
            info["vel_agent"],
            tuple(body.velocity),
            [body.angular_velocity],
        )
    )


def replay(record, *, pixels=False):
    """Recover privileged geometry only after acting. Refuse to score a different rollout."""
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos" if pixels else "state")
    states = []
    a = 0
    try:
        for i, (seed, length) in enumerate(zip(record["seeds"], record["lengths"], strict=True)):
            obs, info = env.reset(seed=int(seed))
            if not 1 <= length <= 300:
                raise ValueError("Unexpected episode length")
            states.append(state_row(env, info, env.unwrapped._get_coverage()))
            if pixels and not np.array_equal(obs["pixels"], record["rgb"][a + i]):
                raise ValueError("Different initial image")
            for j in range(length):
                obs, _, hit, trunc, info = env.step(record["action"][a])
                last = j == length - 1
                if bool(hit or trunc) != last or bool(hit) != (last and record["hit"][i]):
                    raise ValueError("Replay changed terminal outcome")
                states.append(state_row(env, info, info["coverage"]))
                a += 1
                if pixels and not np.array_equal(obs["pixels"], record["rgb"][a + i]):
                    raise ValueError("Image replay drift")
    finally:
        env.close()
    arr = np.array(states)
    if a != len(record["action"]) or not np.isfinite(arr).all():
        raise ValueError("Invalid replay")
    np.testing.assert_allclose(arr[:, 3:5], record["agent"], rtol=0, atol=1e-9)
    mask = np.ones(len(arr), dtype=bool)
    mask[np.cumsum(np.r_[0, record["lengths"][:-1] + 1])] = False
    np.testing.assert_allclose(arr[mask, 8], record["coverage"], rtol=0, atol=1e-9)
    return arr


class TracePool:
    """Pass through the original one-physics-step Hybrid simulator worker protocol."""

    def __init__(self, pool):
        self.pool = pool
        self.seeds = None

    def call(self, op, items):
        if op == "reset":
            if self.seeds is not None:
                raise RuntimeError("Use a fresh recorder for each batch")
            self.seeds = np.array(items, dtype=np.int64)
            self.frames, self.agents, self.actions, self.info = [], [], [], []
        elif op != "step" or np.shape(items) != (len(self.seeds), 1, 2):
            raise ValueError("Expected one real command per environment")
        obs, film = self.pool.call(op, items)
        self.frames.append(obs[0].copy())
        self.agents.append(obs[1].copy())
        if op == "step":
            self.actions.append(items[:, 0].copy())
            self.info.append(obs[6].copy())
        return obs, film

    def finish(self, *, pixels=False):
        info = np.stack(self.info, axis=1)
        valid = info[:, :, 0] == 1
        length = valid.sum(1)
        if not np.array_equal(valid, np.arange(valid.shape[1]) < length[:, None]):
            raise ValueError("Holes in the trajectory")
        if not info[:, -1, 4].all() or np.any(length == 0):
            raise ValueError("Incomplete batch")
        hit = info[:, :, 1].astype(bool)
        final = np.arange(valid.shape[1]) == length[:, None] - 1
        if (hit & ~final).any() or not np.array_equal(hit, (info[:, :, 3] > 0.95) & valid):
            raise ValueError("Invalid first-success semantics")
        obs_mask = np.column_stack([np.ones(len(valid), bool), valid])
        record = {
            "seeds": self.seeds,
            "lengths": length,
            "hit": hit.any(1),
            "rgb": np.stack(self.frames, axis=1)[obs_mask],
            "agent": np.stack(self.agents, axis=1)[obs_mask],
            "action": np.stack(self.actions, axis=1)[valid],
            "coverage": info[:, :, 3][valid],
        }
        record["state"] = replay(record, pixels=pixels)
        return record
