"""Paired 8-action interventions in PushT. No training or open-loop extrapolation."""

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
from traces import state_row


def advance(env, commands):
    for k, cmd in enumerate(commands, 1):
        _, _, hit, truncated, info = env.step(cmd)
        if hit or truncated:
            break
    return bool(hit), float(info["coverage"]), k


def begin(env, seed, commands, expected):
    _, info = env.reset(seed=int(seed))
    if len(commands):
        for a in commands:
            _, _, hit, truncated, info = env.step(a)
            if hit or truncated:
                raise ValueError("terminated in prefix")
    observed = state_row(env, info, env.unwrapped._get_coverage())
    np.testing.assert_allclose(observed, expected, atol=1e-9, rtol=0)


def fork(job):
    root, file = job
    out = root / "branches" / (file.stem + ".json")
    if out.exists():
        return file.stem, len(json.loads(out.read_text()))
    ev = dict(np.load(root / "events" / file.name))
    act = dict(np.load(file))
    for k in ("trajectory_sha", "count", "seeds", "commands"):
        np.testing.assert_array_equal(ev[k], act[k])
    raw = act["sampled"] * act["action_scale"] + act["action_offset"]
    center = act["mu"] * act["action_scale"] + act["action_offset"]
    valid = np.arange(8) < ev["count"][..., None]
    np.testing.assert_array_equal(raw.swapaxes(0, 1)[valid.swapaxes(0, 1)], act["action"])
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    snapshots = []
    offset = 0
    try:
        for i, length in enumerate(ev["lengths"]):
            states = ev["state"][offset + i : offset + i + length + 1]
            actions = act["action"][offset : offset + length]
            offset += length
            seed = ev["seeds"][i]
            # Include BOTH terminal and nonterminal decisions before any data slicing.
            for t in range(0, int(length), 8):
                if states[t, 8] < 0.90:
                    continue
                h = min(8, 300 - t)
                b = t // 8
                begin(env, seed, actions[:t], states[t])
                # From the *exact* same pre-decision state, vary only the action jitter.
                sampled, actual, steps = advance(env, raw[b, i, :h])
                assert sampled == bool(ev["binary"][b, i]) and steps == ev["count"][b, i]
                assert abs(actual - states[t + steps, 8]) <= 1e-9
                begin(env, seed, actions[:t], states[t])
                mean, base, msteps = advance(env, center[b, i, :h])
                snapshots.append(
                    {
                        "t": b,
                        "i": i,
                        "sampled": sampled,
                        "actual": actual,
                        "steps": steps,
                        "mean_hit": mean,
                        "base": base,
                        "mean_steps": msteps,
                    }
                )
    finally:
        env.close()
    assert offset == len(act["action"])
    f = out.with_suffix(".partial")
    f.write_text(json.dumps(snapshots))
    f.replace(out)
    return file.stem, len(snapshots)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    jobs = [
        (root, root / "actions" / f"{name}_{j:02d}.npz")
        for j in range(25, 57)
        for name in ("D-1000", "Drep-1000", "D-2000", "Drep-2000")
    ]
    before = time.monotonic()
    with get_context("spawn").Pool(int(os.environ.get("CPU_JOBS", "8"))) as pool:
        n = 0
        for i, (label, m) in enumerate(pool.imap_unordered(fork, jobs), 1):
            n += m
            if i == 1 or i % 8 == 0:
                print(label, i, n, round(time.monotonic() - before, 2), flush=True)
    assert n == 9444
