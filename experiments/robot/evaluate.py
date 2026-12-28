"""Closed-loop tests. Use the LeRobot task, seeds and success criterion, skip only rendering."""

import hashlib
import sys
import time

import numpy as np
import torch
from control import OUT, Features, N, load
from world import TASKS, TEST, budget, create, reset, write


@torch.inference_mode()
def evaluate(task):
    start = time.monotonic()
    core = Features(task)
    w = create(task)
    envs = [w]
    import metaworld

    mt = metaworld.MT1(task, seed=42)
    for i in range(1, len(TEST)):
        v = type(w)(task, obs_type="pixels_agent_pos")
        sim = mt.train_classes[task](render_mode="rgb_array", camera_name="corner2")
        sim.set_task(mt.train_tasks[0])
        sim.model.cam_pos[2] = [0.75, 0.075, 0.7]
        sim.reset()
        sim._freeze_rand_vec = False
        sim.seeded_rand_vec = True
        v._env = sim
        envs.append(v)
    results = {}
    initial = None
    for key in ["expert", 0, 1, 4, 12, 24, N, "reset"]:
        core.reset()
        states = np.stack([reset(e, i) for e, i in zip(envs, TEST, strict=True)])
        if initial is None:
            initial = states.copy()
        np.testing.assert_allclose(states, initial, rtol=0, atol=1e-6)
        head = None if key == "expert" else load(task, N if key == "reset" else key)
        active = np.ones(len(TEST), bool)
        prev = np.zeros((len(TEST), 4), "f")
        log = [dict(seed=i, success=False, reward=0.0, steps=0) for i in TEST]
        for t in range(budget(task)):
            if head is None:
                acts = np.stack(
                    [
                        e.expert_policy.get_action(s.copy()).clip(-1, 1)
                        for e, s in zip(envs, states, strict=True)
                    ]
                )
            else:
                acts = head(core(states, prev, clear=key == "reset")).numpy()
            assert np.isfinite(acts).all()
            for ix in np.flatnonzero(active):
                s, r, d, c, info = envs[ix]._env.step(acts[ix])
                log[ix]["reward"] += float(r)
                log[ix]["steps"] = t + 1
                states[ix] = s
                prev[ix] = acts[ix]
                if d or c or info["success"]:
                    active[ix] = False
                    log[ix]["success"] = bool(info["success"])
            if not active.any():
                break
        results[str(key)] = log
        print(
            task,
            key,
            sum(int(v["success"]) for v in log),
            len(log),
            round(time.monotonic() - start, 2),
        )
        write(
            OUT / f"{task}-test.json",
            dict(
                task=task,
                limit=budget(task),
                test_seeds=TEST,
                initial_hash=hashlib.sha256(initial.tobytes()).hexdigest(),
                runs=results,
            ),
        )
    for e in envs:
        e.close()


if __name__ == "__main__":
    for task in sys.argv[1:] or TASKS:
        evaluate(task)
