"""Independent matched comparison of raw vs registered pixels on shifted cameras."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import json
import hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
import expert
import table_frame
from pure_pixels import FROZEN

ENV = None
START = 29000000


def perturb(rgb, offset):
    dx, dy = offset
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        rgb, mat, (96, 96), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
    )


def trial(row):
    global ENV
    seed, case, offset, corrected = row
    if ENV is None:
        cv2.setNumThreads(1)
        ENV = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
        assert ENV.spec.max_episode_steps == 300
    obs, _ = ENV.reset(seed=seed)
    policy = table_frame.TableRegistered() if corrected else expert.Rules()
    digest = hashlib.sha256()
    missed = 0
    scores = []
    elapsed = 0
    from time import perf_counter_ns

    for i in range(300):
        rgb = perturb(obs, offset)
        t = perf_counter_ns()
        cmd = policy.act(rgb)
        elapsed += perf_counter_ns() - t
        if corrected:
            missed += int(policy.offset != offset)
        assert ENV.action_space.contains(cmd)
        digest.update(cmd.tobytes())
        obs, _, success, timeout, info = ENV.step(cmd)
        scores.append(float(info["coverage"]))
        assert bool(success) == (scores[-1] > 0.95)
        if success or timeout:
            break
    assert success or (i == 299 and timeout)
    return dict(
        seed=seed,
        case=case,
        registered=corrected,
        steps=i + 1,
        hit=bool(success),
        reach=max(scores) >= 0.9,
        peak=max(scores),
        command_sha=digest.hexdigest(),
        missed=missed,
        elapsed=elapsed,
    )


def main():
    assert hashlib.sha256(Path(expert.__file__).read_bytes()).hexdigest() == FROZEN
    sha = hashlib.sha256(Path(table_frame.__file__).read_bytes()).hexdigest()
    rng = np.random.default_rng(679)
    starts = range(START, START + 100)
    cases = {
        "unchanged": [(0, 0)] * 100,
        "right1": [(1, 0)] * 100,
        "right2": [(2, 0)] * 100,
        "random_xy": [tuple(map(int, t)) for t in rng.integers(-3, 4, (100, 2))],
    }
    tasks = [
        (seed, case, offset, registered)
        for case, offsets in cases.items()
        for seed, offset in zip(starts, offsets, strict=True)
        for registered in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(trial, tasks, chunksize=4))
    assert sha == hashlib.sha256(Path(table_frame.__file__).read_bytes()).hexdigest()
    base = [r for r in results if r["case"] == "unchanged" and not r["registered"]]
    out = dict(start=START, n=len(starts), policy=FROZEN, wrapper=sha, cases={})
    for case in cases:
        for registered in (False, True):
            rows = [r for r in results if r["case"] == case and r["registered"] == registered]
            assert [r["seed"] for r in rows] == list(starts)

            def total(key, rows=rows):
                return sum(r[key] for r in rows)

            out["cases"].setdefault(case, {})["corrected" if registered else "raw"] = dict(
                wins=total("hit"),
                reach=total("reach"),
                mean_peak=total("peak") / len(rows),
                mean_steps=total("steps") / len(rows),
                pixel_shift_errors=total("missed") if registered else None,
                actions=total("steps"),
                policy_us=total("elapsed") / 1e3 / total("steps"),
                action_matches=sum(
                    x["command_sha"] == y["command_sha"]
                    for x, y in zip(rows, base, strict=True)
                ),
            )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
