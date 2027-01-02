"""Offline-only RGB pairs from archived PushT motion. Distill a teacher on the unwarped view."""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import cv2
import numpy as np
import gymnasium as gym
import gym_pusht  # noqa: F401
import pygame
from gym_pusht.envs.pymunk_override import DrawOptions
import expert
from bank import atomic_json

H = 4
FIRST = 44000000


def blank_renderer(raw):
    def blank():
        screen = pygame.Surface((512, 512))
        screen.fill((255, 255, 255))
        raw.space.debug_draw(DrawOptions(screen))
        return screen

    raw._draw = blank


def render(raw, row):
    # Recreate only the two rigid bodies. The target is never drawn.
    x, y, angle, px, py = row
    raw.block.angle = angle
    raw.block.position = (x, y)
    raw.agent.position = (px, py)
    raw.space.reindex_shapes_for_body(raw.block)
    raw.space.reindex_shapes_for_body(raw.agent)
    rgb = raw.get_obs()
    c, u, a = expert.measure(rgb)
    if c is None or a is None:
        return None
    return rgb, np.array([c.real, c.imag, u.real, u.imag, a.real, a.imag], dtype="f")


def shard(job, folder):
    group, files = job
    cv2.setNumThreads(1)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    raw = env.unwrapped
    blank_renderer(raw)
    env.reset(seed=1)
    rng = np.random.default_rng(53500 + group)
    frames = []
    poses = []
    cmds = []
    split = []
    ids = set()
    drop = 0
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            s = d["state"][:, :5].copy()
            a = d["action"]
            seeds = d["seeds"]
            lengths = d["lengths"]
        i = j = 0
        for seed, L in zip(seeds, lengths, strict=True):
            ids.add(int(seed))
            if L >= H:
                # Cover early exploration, arbitrary motion and late fine corrections.
                for lo, hi in (
                    (0, min(32, L - H + 1)),
                    (0, L - H + 1),
                    (max(0, L - H - 59), L - H + 1),
                ):
                    k = int(rng.integers(lo, hi))
                    p = render(raw, s[i + k])
                    q = render(raw, s[i + k + H])
                    if p is None or q is None:
                        drop += 1
                        continue
                    frames.append((p[0], q[0]))
                    poses.append((p[1], q[1]))
                    cmds.append(a[j + k : j + k + H])
                    split.append(seed % 10 == 0)
            i += L + 1
            j += L
    env.close()
    out = folder / f"{group:03}.npz"
    temp = out.with_suffix(".partial")
    with open(temp, "wb") as f:
        np.savez(
            f,
            rgb=np.asarray(frames),
            pose=np.asarray(poses),
            command=np.asarray(cmds, dtype="f"),
            val=np.asarray(split, bool),
        )
    os.replace(temp, out)
    return len(frames), sum(map(int, split)), drop, ids


def build(archive, out):
    out.mkdir(exist_ok=True, parents=True)
    files = sorted(archive.glob("*.npz"))
    assert len(files) == 1056
    tasks = list(enumerate(np.array_split(files, 66)))
    starts = set()
    total = val = drop = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for j, (n, v, d, ids) in enumerate(pool.map(partial(shard, folder=out), tasks)):
            total += n
            val += v
            drop += d
            starts.update(ids)
            if j % 8 == 7:
                print("shards", j + 1, "pairs", total, flush=True)
    assert starts.isdisjoint(range(FIRST, FIRST + 1000)) and starts.isdisjoint(
        range(43500000, 43501000)
    )
    record = dict(
        shards=len(tasks),
        train=total - val,
        val=val,
        dropped=drop,
        train_starts=sum(k % 10 != 0 for k in starts),
        val_starts=sum(k % 10 == 0 for k in starts),
        horizon=H,
    )
    atomic_json(out / "complete.json", record)
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.archive, a.out)
