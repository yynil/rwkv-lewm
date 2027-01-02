"""Stress test without drawing the target. Only the decision objective receives it."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import cv2
import pygame
import expert
from gym_pusht.envs.pymunk_override import DrawOptions
from bank import atomic_json, sha
from closed import PANELS, PIN, reduce
from controller import ContactPolicy, effects
import gymnasium as gym


def set_scene(env, seed, moved):
    raw = env.unwrapped

    def blank():
        screen = pygame.Surface((512, 512))
        screen.fill((255, 255, 255))
        raw.space.debug_draw(DrawOptions(screen))
        return screen

    raw._draw = blank
    obs, _ = env.reset(seed=seed)
    if moved:
        rng = np.random.default_rng(91820000 + seed)
        center = complex(*rng.uniform(172, 340, 2))
        theta = rng.uniform(-np.pi, np.pi)
        u = np.exp(1j * theta)
        point = center - 45j * u
        raw.goal_pose = np.array([point.real, point.imag, theta])
        assert np.array_equal(obs, raw.get_obs())
    else:
        center = expert.GOAL
        u = expert.GOAL_U
    return obs, center, u


def evaluate_block(base, moved, table):
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    rows = []
    for seed in range(base, base + 10):
        paired = []
        for arm in ("learned", "rule"):
            rgb, center, u = set_scene(env, seed, moved)
            before = expert.GOAL, expert.GOAL_U
            try:
                if arm == "rule":
                    expert.GOAL, expert.GOAL_U = center, u
                    agent = expert.Rules()
                else:
                    agent = ContactPolicy(table, center, u)
                covers = []
                for _ in range(300):
                    action = agent.act(rgb)
                    assert env.action_space.contains(action)
                    rgb, _, hit, cut, info = env.step(action)
                    covers.append(float(info["coverage"]))
                    assert (covers[-1] > 0.95) == hit == info["is_success"]
                    if hit or cut:
                        break
            finally:
                expert.GOAL, expert.GOAL_U = before
            i = next((j for j, x in enumerate(covers) if x >= 0.90), None)
            paired.append(
                [
                    int(hit),
                    len(covers),
                    max(covers),
                    int(i is not None),
                    int(i is not None and min(covers[i:]) < 0.90),
                ]
            )
        rows.append(paired)
    env.close()
    return rows


def static(root, table):
    first, n = PANELS["fresh"]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for moved, tag in [(False, "blank"), (True, "moved")]:
            rows = []
            for result in ex.map(
                partial(evaluate_block, moved=moved, table=table),
                range(first, first + n, 10),
            ):
                rows.extend(result)
            stats = reduce(np.asarray(rows), ("learned", "rule"))
            atomic_json(root / f"{tag}.json", stats)
            print(tag, stats, flush=True)


def online_test(root, table):
    import torch
    from online import Run, run, ContactWorld

    class Scene(Run):
        def __init__(self, seed, table, moved):
            self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
            self.rgb, center, u = set_scene(self.env, seed, moved)
            self.policy = ContactPolicy(table, center, u)
            self.past = []
            self.cover = []

    torch.set_num_threads(1)
    ck = torch.load(root / "last.pt", map_location="cpu", mmap=True, weights_only=True)
    m = ContactWorld()
    m.load_state_dict(ck["model"], strict=True)
    m.cuda().eval()
    for moved, tag in [(False, "blank"), (True, "moved")]:
        run(m, table, root, tag, 4, partial(Scene, moved=moved), PANELS["fresh"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    assert sha(expert.__file__) == PIN
    cv2.setNumThreads(1)
    table = effects(np.load(args.root / "responses.npy"))
    (online_test if args.online else static)(args.root, table)
