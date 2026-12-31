"""Run the frozen RGB rule policy with PushT's unmodified 300-step time limit."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter, perf_counter_ns

import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import expert

PANELS = {
    "fixed": (1000, 100),
    "reserved": (73000, 100),
    "fresh": (970000, 1000),
    "dev": (38000, 100),
}
HORIZON = 300
ENV = None


def score(poses, coverage, success):
    """Post-episode measurements only. These variables never enter Rules.act."""
    c = np.asarray(coverage, dtype=np.float64)
    s = np.asarray(poses, dtype=np.float64)
    assert 1 <= len(c) <= HORIZON and (success or len(c) == HORIZON)
    assert s.shape == (len(c), 3) and np.isfinite(s).all() and np.isfinite(c).all()
    assert bool(c[-1] > 0.95) == success and not (c[:-1] > 0.95).any()
    indices = np.flatnonzero(c >= 0.90)
    reached = bool(indices.size)
    first90 = int(indices[0] + 1) if reached else None
    slip = bool(reached and (c[first90 - 1 :] < 0.90).any())
    opportunity = reached and first90 <= HORIZON - 24
    stall = False
    if reached and len(c) - first90 >= 24:
        xy = np.lib.stride_tricks.sliding_window_view(s[first90 - 1 :], 25, axis=0)
        steady = np.max(np.abs(xy - xy[:, :, :1]), axis=(1, 2)) < 1e-7
        high = np.lib.stride_tricks.sliding_window_view(c[first90 - 1 :], 25).min(1) >= 0.9
        stall = bool(np.any(steady & high))
    assert not stall or opportunity
    return dict(
        steps=len(c),
        success=success,
        coverage=float(c.max()),
        final=float(c[-1]),
        reach90=reached,
        first90=first90,
        opportunity=opportunity,
        stall24=stall,
        slip=slip,
        calls=len(c),
        after90_steps=len(c) - first90 if reached else None,
    )


def episode(seed):
    global ENV
    cv2.setNumThreads(1)
    if ENV is None:
        ENV = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
        assert ENV.spec.max_episode_steps == HORIZON
    obs, _ = ENV.reset(seed=seed)
    policy = expert.Rules()
    cov, poses, elapsed = [], [], []
    states = Counter()
    commands = sha256()
    for _ in range(HORIZON):
        # Withhold the measured pusher position as well as the score and state.
        image = obs["pixels"].copy()
        start = perf_counter_ns()
        action = policy.act(image)
        elapsed.append(perf_counter_ns() - start)
        assert action.shape == (2,) and action.dtype == np.float32
        assert np.isfinite(action).all() and 0 <= action.min() and action.max() <= 512
        assert np.array_equal(image, obs["pixels"])
        commands.update(action.tobytes())
        states[policy.state] += 1
        obs, _, done, truncated, info = ENV.step(action)
        cov.append(info["coverage"])
        poses.append(info["block_pose"].copy())
        if done or truncated:
            break
    assert done or truncated
    assert bool(info["is_success"]) == bool(done)
    record = score(poses, cov, bool(done))
    return dict(
        seed=seed, **record, mode_counts=dict(states), actions_sha256=commands.hexdigest()
    ), elapsed


def interval(k, n):
    z = 1.959963984540054
    p = k / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = p + z * z / (2 * n)
    return [max(0, (c - h) / (1 + z * z / n)), min(1, (c + h) / (1 + z * z / n))]


def summarize(rows, elapsed, wall):
    n = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    wins = total("success")
    assert len(elapsed) == total("steps")
    times = np.array(elapsed) / 1e6
    steps = [r["steps"] for r in rows]
    modes = Counter()
    for row in rows:
        modes.update(row["mode_counts"])
    return dict(
        n=n,
        successes=wins,
        rate=wins / n,
        wilson95=interval(wins, n),
        coverage=total("coverage") / n,
        hit90=total("reach90"),
        converted=sum(r["reach90"] and r["success"] for r in rows),
        stall24=total("stall24"),
        opportunity=total("opportunity"),
        slip=total("slip"),
        steps=sum(steps),
        mean_steps=sum(steps) / n,
        median_steps=float(np.median(steps)),
        p95_steps=float(np.percentile(steps, 95)),
        max_steps=max(steps),
        mode_counts=dict(modes),
        controller_mean_ms=float(times.mean()),
        controller_p50_ms=float(np.median(times)),
        controller_p95_ms=float(np.percentile(times, 95)),
        wall_s=wall,
    )


def save_new(dest, result):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    pending = Path(f.name)
    try:
        assert json.loads(pending.read_bytes()) == result
        os.link(pending, dest)
    finally:
        pending.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--panels", choices=PANELS, nargs="+", default=["fixed", "reserved", "fresh"]
    )
    args = parser.parse_args()
    assert len(args.panels) == len(set(args.panels)) and args.workers > 0
    for panel in args.panels:
        if (args.out / (panel + ".json")).exists():
            raise FileExistsError(
                "Choose a new output directory to preserve the original results"
            )
    source = Path(expert.__file__)
    fingerprint = sha256(source.read_bytes()).hexdigest()
    runner = sha256(Path(__file__).read_bytes()).hexdigest()
    deps = {
        p: version(p)
        for p in ("gym-pusht", "gymnasium", "pymunk", "pygame", "shapely", "numpy")
    }
    deps["opencv"] = cv2.__version__
    print(f"Rules {fingerprint}", flush=True)
    for panel in args.panels:
        start, count = PANELS[panel]
        seeds = range(start, start + count)
        t0 = perf_counter()
        if args.workers == 1:
            pairs = list(map(episode, seeds))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pairs = list(pool.map(episode, seeds, chunksize=2))
        seconds = perf_counter() - t0
        rows = [r for r, _ in pairs]
        assert [r["seed"] for r in rows] == list(seeds)
        assert sha256(source.read_bytes()).hexdigest() == fingerprint
        timing = [x for _, tt in pairs for x in tt]
        summary = summarize(rows, timing, seconds)
        result = dict(
            panel=panel,
            start=start,
            count=count,
            controller_sha256=fingerprint,
            evaluator_sha256=runner,
            workers=args.workers,
            versions=deps,
            summary=summary,
            rows=rows,
        )
        save_new(args.out / (panel + ".json"), result)
        print(panel, summary, flush=True)


if __name__ == "__main__":
    main()
