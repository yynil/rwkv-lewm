"""Run the LeRobot wrapper, retaining every RGB frame, executed action and reward."""

import os
import sys

import numpy as np
import torch
from control import Features, N, load
from world import ROOT, TASKS, TEST, budget, create


@torch.inference_mode()
def record(task, seed=TEST[0]):
    folder = ROOT / "frames"
    folder.mkdir(exist_ok=True)
    w = create(task)
    core = Features(task)
    ref = None
    for key in [str(N), "expert", "0"]:
        path = folder / f"{task}-{seed}-{key}.npz"
        if path.exists():
            continue
        obs, _ = w.reset(seed=seed)
        state = w._env._get_obs()
        if ref is None:
            ref = state.copy()
        np.testing.assert_allclose(state, ref, atol=1e-6, rtol=0)
        core.reset()
        if key != "expert":
            head = load(task, int(key))
        rgb = [obs["pixels"]]
        rewards = []
        actions = []
        prev = np.zeros(4, "f")
        for step in range(budget(task)):
            if key == "expert":
                a = w.expert_policy.get_action(state.copy()).clip(-1, 1)
            else:
                a = head(core(state[None], prev[None]))[0].numpy()
            assert np.isfinite(a).all() and a.shape == (4,)
            obs, r, d, t, info = w.step(a)
            state = w._env._get_obs()
            prev = a.copy()
            rgb.append(obs["pixels"])
            actions.append(prev)
            rewards.append(r)
            if d or t:
                break
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(
                f,
                rgb=rgb,
                success=bool(info["is_success"]),
                actions=actions,
                rewards=rewards,
                initial=ref,
            )
        os.replace(path.with_suffix(".tmp"), path)
        print(task, seed, key, len(actions), info["is_success"], flush=True)
    w.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(sys.argv[1], int(sys.argv[2]))
    else:
        for task in TASKS:
            record(task)
