"""Branch at matched histories. State is private renderer input, never a predictor input."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def scene_batch(index):
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    from router import CONTACT, NORMAL

    rs = np.random.default_rng(7513090 + index)
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    samples = []
    while len(samples) < 128:
        site = int(rs.integers(len(CONTACT)))
        theta = rs.uniform(-np.pi, np.pi)
        u = np.exp(1j * theta)
        c = complex(*rs.uniform(126, 386, 2))
        if abs(c - 256 - 256j) < 47:
            continue
        n = u * NORMAL[site]
        tangent = n * 1j
        contact = c + u * CONTACT[site] + tangent * rs.uniform(-2.35, 2.35)
        gap = 0 if rs.random() < 0.44 else rs.uniform(0.1, 21)
        speed = 0 if rs.random() < 0.56 else rs.uniform(1.0, 33.0)
        base = contact - gap * n
        start = base - speed * n
        previous = base + speed * n * rs.uniform(0.0, 1.05)
        if min(start.real, start.imag, 512 - start.real, 512 - start.imag) < 22:
            continue
        if max(abs(c.real - 256), abs(c.imag - 256)) > 130:
            continue
        commands = []
        histories = []
        valid = True
        for depth in [
            0.0,
            rs.uniform(-38, -5),
            rs.uniform(1.0, 9),
            rs.uniform(9.0, 25),
            rs.uniform(25.0, 49),
        ]:
            delta = depth * n
            if depth:
                delta += (
                    tangent
                    * rs.uniform(-1, 1)
                    * min(abs(depth) * 0.65, 13)
                    * rs.choice([0.0, 0.45, 1.0])
                )
            target = base + delta
            first = (
                base
                + delta * rs.choice([1.0, 1.0, 1.0, 2.7])
                + (0.25 * speed * n if depth else 0j)
            )
            sequence = [previous] * 2 + [first] + [target] * 3
            a = np.array([[p.real, p.imag] for p in sequence], dtype="f").clip(0, 512)
            _, info = env.reset(
                seed=1,
                options=dict(
                    reset_to_state=[start.real, start.imag, c.real, c.imag - 45, theta]
                ),
            )
            frames = [[*info["block_pose"], *info["pos_agent"]]]
            for act in a:
                _, _, done, cut, info = env.step(act)
                if done or cut:
                    valid = False
                    break
                frames.append([*info["block_pose"], *info["pos_agent"]])
            if not valid:
                break
            histories.append(frames)
            commands.append(a)
        if valid:
            obs = np.asarray(histories, dtype="f")
            assert np.array_equal(obs[:, :3], np.repeat(obs[:1, :3], 5, 0))
            aa = np.array(commands, dtype="f")
            assert (aa[:, :2] == aa[0, :2]).all()
            order = rs.permutation(5)
            samples.append((obs[order], aa[order]))
    env.close()
    return tuple(np.stack(t) for t in zip(*samples))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dst", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    start = time.monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        chunks = []
        for k, chunk in enumerate(pool.map(scene_batch, range(208))):
            chunks.append(chunk)
            if k % 16 == 15:
                print(
                    "histories",
                    (k + 1) * 128,
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    states, actions = (np.concatenate(t) for t in zip(*chunks))
    print(states.shape, actions.shape, flush=True)
    val = np.arange(len(states)) >= 24576
    assert not np.intersect1d(
        states[~val, 0, 0, :2].copy().view("V8").ravel(),
        states[val, 0, 0, :2].copy().view("V8").ravel(),
    ).size
    with open(a.dst.with_suffix(".part"), "wb") as f:
        np.savez(f, world=states, cmd=actions, val=val)
    os.replace(a.dst.with_suffix(".part"), a.dst)
