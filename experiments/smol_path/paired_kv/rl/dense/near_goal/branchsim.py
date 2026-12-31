"""Exact replay of each branch prefix. State, velocities and pixels must match before resuming."""

import multiprocessing as mp
import traceback

import numpy as np


def worker(pipe):
    import gym_pusht  # noqa: F401 - register PushT-v0
    import gymnasium as gym
    from traces import state_row

    envs = []
    try:
        while True:
            cmd, items = pipe.recv()
            if cmd == "end":
                break
            if cmd == "init":
                for env in envs:
                    env.close()
                envs = []
                done = []
                obs = []
                sc = []
                for scene, act, ref, image in items:
                    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
                    env.reset(seed=scene)
                    for a in act:
                        o, _, hit, timeout, info = env.step(a)
                        assert not hit and not timeout
                    assert np.array_equal(o["pixels"], image)
                    np.testing.assert_allclose(
                        state_row(env, info, info["coverage"]), ref, atol=1e-9, rtol=0
                    )
                    envs.append(env)
                    done.append(False)
                    obs.append(o)
                    sc.append(info["coverage"])
                pipe.send(True)
            elif cmd == "step":
                out = []
                for i, (env, a) in enumerate(zip(envs, items, strict=True)):
                    hit = False
                    if not done[i]:
                        obs[i], _, hit, end, info = env.step(a)
                        sc[i] = info["coverage"]
                        assert (sc[i] > 0.95) == bool(hit)
                        done[i] = bool(hit or end)
                    out.append((obs[i]["pixels"], obs[i]["agent_pos"], sc[i], hit, done[i]))
                pipe.send(out)
            else:
                raise ValueError(cmd)
    except Exception:  # noqa: BLE001 - pass the original worker traceback to the parent
        pipe.send(traceback.format_exc())
    finally:
        for env in envs:
            env.close()
        pipe.close()


class BranchPool:
    def __init__(self, n=8):
        self.pipes = []
        self.sub = []
        ctx = mp.get_context("spawn")
        for _ in range(n):
            a, b = ctx.Pipe()
            self.sub.append(ctx.Process(target=worker, args=(b,), daemon=True))
            self.sub[-1].start()
            b.close()
            self.pipes.append(a)

    def send(self, cmd, x):
        for pipe, ids in zip(self.pipes, np.array_split(np.arange(len(x)), len(self.pipes))):
            pipe.send((cmd, [x[i] for i in ids]))

    def get(self):
        out = [pipe.recv() for pipe in self.pipes]
        for x in out:
            if isinstance(x, str):
                raise TypeError(x)
        return out

    def step(self, x):
        self.send("step", x)
        out = [sample for chunk in self.get() for sample in chunk]
        return [np.stack(v) for v in zip(*out)]

    def close(self):
        for p in self.pipes:
            try:
                p.send(("end", []))
            except OSError:
                pass
        for p in self.sub:
            p.join(timeout=3)
