"""Native RGB OpenCV benchmark. Only executable in the reference process."""

import argparse
import time
from pathlib import Path
from bank import atomic_json
import numpy as np


def run(first, n):
    import cv2
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    from expert import Rules

    cv2.setNumThreads(1)
    sim = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    start = time.monotonic()
    result = []
    for seed in range(first, first + n):
        player = Rules()
        frame, _ = sim.reset(seed=seed)
        score = []
        for step in range(300):
            action = player.act(frame)
            frame, _, done, cut, info = sim.step(action)
            score.append(info["coverage"])
            assert (score[-1] > 0.95) == done
            if done or cut:
                break
        result.append((int(done), len(score), max(score)))
    sim.close()
    win, steps, peak = np.asarray(result).T
    return dict(
        first=first,
        n=n,
        success=int(win.sum()),
        mean_steps=float(steps.mean()),
        p95_steps=float(np.quantile(steps, 0.95)),
        peak=float(peak.mean()),
        elapsed=time.monotonic() - start,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=49000000)
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    d = run(a.first, a.n)
    print(d)
    atomic_json(a.out, d)
