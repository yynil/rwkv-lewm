"""Check real image output, dynamics, action shape and stepping. These are not policy scores."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent


def test(name):
    if name.startswith("Aloha"):
        import gym_aloha  # noqa: F401  Registers both ALOHA simulators.
        import gymnasium as gym

        env = gym.make("gym_aloha/" + name, obs_type="pixels_agent_pos")

        def frame(obs):
            return obs["pixels"]["top"]
    else:
        from lerobot.sim.integrations import libero, robocerebra

        if name == "robocerebra":
            factories = robocerebra.env_fns(
                "libero_10",
                1,
                gym_kwargs={"task_ids": [0], "obs_type": "pixels_agent_pos"},
                camera_name_mapping={
                    "agentview_image": "image",
                    "robot0_eye_in_hand_image": "wrist_image",
                },
                init_states=False,
            )
            env = factories["libero_10"][0][0]()
        else:
            env = libero.LiberoEnv(
                libero._get_suite(name), 0, name, obs_type="pixels_agent_pos", init_states=False
            )

        def frame(obs):
            return np.concatenate([np.flip(img, (0, 1)) for img in obs["pixels"].values()], axis=1)

    try:
        obs, info = env.reset(seed=3072)
        start = frame(obs).copy()
        if name.startswith("Aloha"):
            a = obs["agent_pos"].copy().astype("f")
        else:
            a = np.array([0.2, 0.0, 0.05, 0.0, 0.0, 0.0, -1.0], "f")
        assert a.shape == env.action_space.shape
        for i in range(12):
            if name.startswith("Aloha"):
                a[0] += 0.006
            obs, reward, done, trunc, info = env.step(a)
            if done or trunc:
                break
        end = frame(obs)
        assert np.isfinite(end).all() and end.std() > 1 and not np.array_equal(start, end)
        Image.fromarray(np.vstack([start, end])).save(root / "outputs" / f"{name}.png")
        row = {
            "env": name,
            "steps": i + 1,
            "action": len(a),
            "image": list(end.shape),
            "mean_pixel_change": float(np.abs(end.astype(float) - start).mean()),
            "trained": False,
        }
        (root / "results" / f"{name}.json").write_text(json.dumps(row, indent=2))
        print(row, flush=True)
    finally:
        env.close()


for task in sys.argv[1:]:
    test(task)
