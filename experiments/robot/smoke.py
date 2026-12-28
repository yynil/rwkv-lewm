import importlib.metadata as im

for p in ["lerobot", "torch", "metaworld", "mujoco", "gym-aloha"]:
    print(p, im.version(p))
import time

from lerobot.sim.integrations.metaworld import MetaworldEnv
from PIL import Image

env = MetaworldEnv("push-v3", obs_type="pixels_agent_pos")
try:
    obs, info = env.reset(seed=101)
    from OpenGL.GL import GL_RENDERER, glGetString

    print("renderer", glGetString(GL_RENDERER), obs["pixels"].shape, obs["agent_pos"])
    Image.fromarray(obs["pixels"]).save("results/initial.png")
    s = env._env._get_obs()
    print("raw", s)
    t = time.monotonic()
    for i in range(150):
        action = env.expert_policy.get_action(s.copy()).clip(-1, 1)
        obs, r, done, cut, inf = env.step(action)
        s = env._env._get_obs()
        if done or cut:
            break
    print(i + 1, inf, time.monotonic() - t)
    Image.fromarray(obs["pixels"]).save("results/end.png")
finally:
    env.close()
