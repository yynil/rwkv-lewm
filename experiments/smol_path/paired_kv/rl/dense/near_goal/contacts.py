"""Independent CPU replay of physical contacts and branch outcomes from recorded commands."""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from near_goal import batches


def replay(args):
    import gym_pusht  # noqa: F401 - register PushT-v0
    import gymnasium as gym

    seq, scene, a, c, b, k = args
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    obs, _ = env.reset(seed=scene)
    # Exclude wall collisions. Keep the original callback and verify the replay.
    sim = env.unwrapped
    hit_block = False

    def post_solve(arbiter, space, data):
        nonlocal hit_block
        sim._handle_collision(arbiter, space, data)
        left, right = (shape.body for shape in arbiter.shapes)
        if (
            (left is sim.agent and right is sim.block) or (left is sim.block and right is sim.agent)
        ) and arbiter.contact_point_set.points:
            hit_block = True

    sim.collision_handeler.post_solve = post_solve
    contact = np.zeros(len(a), bool)
    travel = np.zeros(len(a))
    ever = []
    last = obs[:2]
    poses = []
    try:
        for t, action in enumerate(a):
            hit_block = False
            obs, _, hit, end, info = env.step(action)
            assert not (end or hit) or t == len(a) - 1
            contact[t] = hit_block
            assert not hit_block or info["n_contacts"] > 0
            travel[t] = np.linalg.norm(info["pos_agent"] - last)
            last = info["pos_agent"]
            ever.append(info["coverage"])
            poses.append(info["block_pose"])
    finally:
        env.close()
    np.testing.assert_allclose(ever, c, atol=1e-9, rtol=0)
    starts = np.flatnonzero(contact[b:])
    first = int(starts[0] + 1) if len(starts) else -1
    poses = np.stack(poses)
    if k == "raw":
        assert hit or end
        rows = []
        for j in range(8, len(a) - 8, 8):
            if c[j - 1] < 0.9:
                continue
            flat = abs(c[j - 1] - c[j + 7]) < 1e-10
            rows.append(
                (seq, j, int(flat), int(any(contact[j : j + 8])), round(travel[j : j + 8].sum(), 5))
            )
        return rows
    return [
        (
            *(seq if isinstance(seq, tuple) else (seq,)),
            b,
            k,
            first,
            round(travel[b:].sum(), 5),
            round(travel[b : b + 8].sum(), 5),
            int(np.max(abs(poses[b:] - poses[b - 1])) < 1e-7),
            int(max(ever[b:]) > 0.95),
        )
    ]


def main(which, w, fresh):
    episodes = []
    raw = []
    for group, arm, rnd, p, _, _ in batches(fresh, w / "live"):
        with np.load(p) as a:
            lens = a["lengths"]
            acts = a["action"]
            cs = a["coverage"]
            seeds = a["seeds"]
        j = 0
        for length, seed in zip(lens, seeds, strict=True):
            i = len(episodes)
            n = int(length)
            record = (i, int(seed), acts[j : j + n], cs[j : j + n])
            if which == "raw" and (cs[j : j + n] >= 0.9).any():
                raw.append((*record, 0, "raw"))
            episodes.append(record)
            j += n
    if which == "raw":
        header = ["episode", "t", "flat", "touch", "path"]
    else:
        header = ["episode", "t", "cycle", "contact_step", "path", "path8", "stationary", "hit"]
        if which in ("r24", "extended"):
            header = ["policy"] + header
            paths = [sorted((w / which).glob("*.npz"))]
        else:
            paths = [
                sorted((w / "branch").glob(f"{which}-{src}-*.npz")) for src in ("1000", "2000")
            ]
        for group in paths:
            for file in group:
                with np.load(file) as a:
                    y = a["cover"]
                    active = a["active"]
                    actions = a["act"]
                    for j, (i, t) in enumerate(zip(a["ids"], a["time"], strict=True)):
                        idx, seed, prefix, c = episodes[i]
                        if which in ("r24", "extended"):
                            idx = (str(a["policy"]), idx)
                        assert seed == a["scene"][j]
                        for k, period in enumerate(("8", "4", "2", "8+jitter")[: len(y)]):
                            act = np.concatenate([prefix[:t], actions[k, j, active[k, j]]])
                            cov = np.concatenate([c[:t], y[k, j, active[k, j]]])
                            raw.append((idx, seed, act, cov, int(t), period))
    print("Replaying", len(raw), "prefixes", flush=True)
    with ProcessPoolExecutor(max_workers=9) as pool:
        records = [r for rows in pool.map(replay, raw, chunksize=12) for r in rows]
    print("verified", len(records), flush=True)
    with open(w / f"{which}_contact.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        assert mode in ("raw", "first", "mid", "r24", "extended")
        main(mode, Path(os.environ["W"]), Path(os.environ["F"]))
