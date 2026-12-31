"""Check the starting observation against the prior policy reports without running a controller."""

import hashlib
import json
import numpy as np
import gymnasium as gym
import gym_pusht  # noqa: F401


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def keys():
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    result = {}
    for label, start in [("eval", 1000), ("new", 73000)]:
        blocks = []
        for i in range(start, start + 100, 10):
            obs = [env.reset(seed=j)[0] for j in range(i, i + 10)]
            blocks.append(
                digest(*[np.stack([x[k] for x in obs]) for k in ("pixels", "agent_pos")])
            )
        result[label] = blocks
    env.close()
    return result


if __name__ == "__main__":
    print(json.dumps(keys()))
