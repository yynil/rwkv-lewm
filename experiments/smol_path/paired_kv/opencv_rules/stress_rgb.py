"""Paired camera sensitivity checks. The physics, goal, rewards and policy stay fixed."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np

import expert
from pure_pixels import FROZEN

ENV = None
CASES = ["reference", "brightness_90pct", "shift_right_1px", "shift_right_2px"]


def run(test):
    global ENV
    case, seed = test
    if ENV is None:
        assert hashlib.sha256(Path(expert.__file__).read_bytes()).hexdigest() == FROZEN
        cv2.setNumThreads(1)
        ENV = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
        assert ENV.spec.max_episode_steps == 300
    rgb, _ = ENV.reset(seed=seed)
    controller = expert.Rules()
    scores = []
    for t in range(300):
        if case == CASES[1]:
            image = cv2.convertScaleAbs(rgb, alpha=0.90)
        elif case in CASES[2:]:
            dx = 1 if case == CASES[2] else 2
            image = cv2.copyMakeBorder(rgb[:, :-dx], 0, 0, dx, 0, cv2.BORDER_REPLICATE)
        else:
            assert case == CASES[0]
            image = rgb.copy()
        action = controller.act(image)
        assert ENV.action_space.contains(action)
        rgb, _, hit, timeout, info = ENV.step(action)
        scores.append(float(info["coverage"]))
        assert bool(hit) == (scores[-1] > 0.95)
        if hit or timeout:
            break
    assert hit or (timeout and t == 299)
    return case, seed, bool(hit), len(scores), max(scores)


def main():
    starts = range(28200000, 28200100)
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(run, [(case, seed) for seed in starts for case in CASES], chunksize=4)
        )
    report = dict(first=starts.start, n=len(starts), policy_sha=FROZEN, cases={})
    for case in CASES:
        rr = [r for r in results if r[0] == case]
        assert [r[1] for r in rr] == list(starts)
        report["cases"][case] = dict(
            wins=sum(r[2] for r in rr),
            reach90=sum(r[4] >= 0.90 for r in rr),
            mean_steps=float(np.mean([r[3] for r in rr])),
            peak=float(np.mean([r[4] for r in rr])),
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
