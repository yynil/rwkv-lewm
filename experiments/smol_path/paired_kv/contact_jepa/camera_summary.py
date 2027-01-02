"""Aggregate completed rollouts. Simulator geometry is used here only for a diagnostic."""

from pathlib import Path
import argparse
import json
import gymnasium as gym
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
import expert
from bank import atomic_json
from camera import FIRST, CASES, body_reset, undo


def diagnostic():
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels")
    for seed in range(FIRST, FIRST + 100):
        _, r = env.reset(seed=seed)
        _, q = body_reset(env, seed)
        np.testing.assert_allclose(r["pos_agent"], q["pos_agent"], atol=1e-8)

        def cog(state):
            x, y, t = state["block_pose"]
            return x + 1j * y + 45j * np.exp(1j * t)

        np.testing.assert_allclose(cog(r), cog(q), atol=1e-8)
        np.testing.assert_allclose(
            q["block_pose"][2] - r["block_pose"][2], np.pi / 2, atol=1e-8
        )
    raw = env.unwrapped

    def geometry(c, u):
        z = c - 45j * u
        pose = np.array([z.real, z.imag, np.angle(u)])
        return pymunk_to_shapely(raw.get_goal_pose_body(pose), raw.block.shapes)

    goal = geometry(expert.GOAL, expert.GOAL_U)
    ratios = {}
    for case, values in CASES.items():
        if case in ("body90", "varied"):
            continue
        c, u, _ = undo((expert.GOAL, expert.GOAL_U, None), *values)
        ratios[case] = goal.intersection(geometry(c, u)).area / goal.area
    env.close()
    return ratios


def export(root):
    def one(d, name, n):
        score = json.loads((d / ("online4-" + name + ".json")).read_text())
        stats = json.loads((d / (name + "-detection.json")).read_text())
        assert score["n"] == n and score["horizons"] == 4
        assert 0 <= score["success"] <= score["reach90"] <= n
        assert abs(score["mean_steps"] * n - stats["frames"]) < 1e-6
        return {**score, **stats}

    results = {}
    for case in CASES:
        row = {}
        for mode in ["raw"] if case in ("base", "body90") else ["raw", "known", "auto"]:
            row[mode] = one(root, case + "-" + mode, 100)
        results[case] = row
        print(case, [(mode, r["success"], r["reach90"]) for mode, r in row.items()])
    more = one(root / "extended", "varied-auto", 1000)
    print("extended", more)
    atomic_json(
        root / "camera_results.json",
        dict(
            first=FIRST,
            n=100,
            settings=CASES,
            controller="scratch_5316_online4",
            panels=results,
            extended_auto=more,
            apparent_perfect_alignment=diagnostic(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    export(p.parse_args().out)
