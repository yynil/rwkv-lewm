"""Independent frozen-policy check on a different stream of PushT initial states."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import argparse
import hashlib
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import expert

FROZEN = "bcd26b8e1e4eeac8153112f1126ba5d84cd0252762bb8310f27e404937178285"
_env = None


def simulate(seed):
    global _env
    if _env is None:
        assert hashlib.sha256(Path(expert.__file__).read_bytes()).hexdigest() == FROZEN
        _env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
        assert _env.spec.max_episode_steps == 300
    policy = expert.Rules()
    rgb, _ = _env.reset(seed=seed)
    curve = []
    policy_ns = 0
    for t in range(300):
        assert rgb.shape == (96, 96, 3) and rgb.dtype == np.uint8
        start = time.perf_counter_ns()
        action = policy.act(rgb)
        policy_ns += time.perf_counter_ns() - start
        assert action.dtype == np.float32 and action.shape == (2,) and np.isfinite(action).all()
        assert _env.action_space.contains(action)
        rgb, _, hit, timeout, score = _env.step(action)
        curve.append(float(score["coverage"]))
        assert hit == (curve[-1] > 0.95)
        if hit or timeout:
            break
    assert hit or (timeout and t == 299)
    first = next((i for i, x in enumerate(curve) if x >= 0.90), None)
    return dict(
        seed=seed,
        success=bool(hit),
        steps=len(curve),
        peak=max(curve),
        reach90=first is not None,
        slip=first is not None and min(curve[first:]) < 0.90,
        policy_ns=policy_ns,
    )


def interval(success, n):
    z = 1.95996398454
    p = success / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(p + z * z / (2 * n) + d * h) / (1 + z * z / n) for d in (-1, 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("independent.json"))
    args = parser.parse_args()
    assert not args.output.exists() and __debug__
    n = 10000
    start = 26200000
    before = time.perf_counter()
    with get_context("spawn").Pool(args.workers) as pool:
        rows = list(pool.imap(simulate, range(start, start + n), chunksize=20))
    assert [r["seed"] for r in rows] == list(range(start, start + n))

    def total(k):
        return sum(r[k] for r in rows)

    summary = dict(
        first=start,
        n=n,
        policy_sha=FROZEN,
        wins=total("success"),
        wilson95=interval(total("success"), n),
        reach90=total("reach90"),
        slips=total("slip"),
        peak=total("peak") / n,
        mean_steps=total("steps") / n,
        step_quantiles=np.quantile([r["steps"] for r in rows], [0.1, 0.5, 0.9, 0.99]).tolist(),
        policy_us=total("policy_ns") / 1000 / total("steps"),
        wall_s=time.perf_counter() - before,
        workers=args.workers,
    )
    with args.output.open("x") as f:
        json.dump(dict(summary=summary, rows=rows), f, allow_nan=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
