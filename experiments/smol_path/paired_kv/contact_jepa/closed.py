"""Paired 300-step closed loops. A fresh RGB controller for each reset. No state or reward access."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import argparse
import time
import numpy as np
import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401
import expert
from controller import ContactPolicy, effects
from bank import PANELS, atomic_json, sha

PANELS = dict(zip(("fixed", "held", "fresh"), PANELS))
PIN = "bcd26b8e1e4eeac8153112f1126ba5d84cd0252762bb8310f27e404937178285"
VARIANTS = ("learned", "rule", "first", "no_yaw", "shuffled")


def block(first, variants, table):
    cv2.setNumThreads(1)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    assert env.spec.max_episode_steps == 300
    result = []
    for seed in range(first, first + 10):
        signature = None
        rows = []
        for arm in variants:
            policy = (
                expert.Rules() if arm == "rule" else ContactPolicy(effects(table, arm))
            )
            rgb, _ = env.reset(seed=seed)
            if signature is None:
                signature = rgb.copy()
            else:
                assert np.array_equal(rgb, signature)
            cover = []
            for i in range(300):
                action = policy.act(rgb)
                assert env.action_space.contains(action)
                rgb, _, done, cut, info = env.step(action)
                cover.append(float(info["coverage"]))
                assert done == (cover[-1] > 0.95) == info["is_success"]
                if done or cut:
                    break
            i90 = next((j for j, x in enumerate(cover) if x >= 0.90), None)
            rows.append(
                [
                    int(done),
                    len(cover),
                    max(cover),
                    int(i90 is not None),
                    int(i90 is not None and min(cover[i90:]) < 0.9),
                ]
            )
        result.append(rows)
    env.close()
    return result


def reduce(data, variants):
    out = {}
    for j, k in enumerate(variants):
        hit, n, peak, high, slip = data[:, j].T
        out[k] = dict(
            n=len(n),
            success=int(hit.sum()),
            rate=float(hit.mean()),
            peak=float(peak.mean()),
            mean_steps=float(n.mean()),
            median_steps=float(np.median(n)),
            p95_steps=float(np.quantile(n, 0.95)),
            reach90=int(high.sum()),
            regression=int(slip.sum()),
            conversion=float(hit.sum() / high.sum()) if high.sum() else None,
            learned_only=int((data[:, 0, 0] > hit).sum()),
            other_only=int((data[:, 0, 0] < hit).sum()),
        )
    return out


def evaluate(root, panel, workers):
    assert sha(expert.__file__) == PIN
    first, n = PANELS[panel]
    assert n % 10 == 0
    variants = VARIANTS[:3] if panel == "fresh" else VARIANTS
    table = np.load(root / "responses.npy")
    t = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(
            block, range(first, first + n, 10), repeat(variants), repeat(table)
        ):
            rows.extend(r)
            if len(rows) % 100 == 0:
                print(panel, len(rows), round(time.monotonic() - t, 1), flush=True)
    assert len(rows) == n
    report = reduce(np.asarray(rows), variants)
    atomic_json(root / (panel + ".json"), report)
    # Only aggregate metrics leave this process.
    print(panel, report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for panel in args.panels:
        evaluate(args.root, panel, args.workers)
