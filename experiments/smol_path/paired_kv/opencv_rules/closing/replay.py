"""Check each recorded E action and branch once at three possible gates."""

import math
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import expert

FROZEN = "bcd26b8e1e4eeac8153112f1126ba5d84cd0252762bb8310f27e404937178285"
assert (
    __debug__
    and hashlib.sha256(Path(expert.__file__).read_bytes()).hexdigest() == FROZEN
)
cv2.setNumThreads(1)


def state_row(env, info, c):
    b = env.unwrapped.block
    return np.concatenate(
        (
            info["block_pose"],
            info["pos_agent"],
            info["goal_pose"],
            [c],
            info["vel_agent"],
            tuple(b.velocity),
            [b.angular_velocity],
        )
    )


def data(seed, first, k):
    d = Path(f"inputs/E-{seed}")
    tag = "eval" if first == 1000 else "new"
    panel = json.loads((d / f"{tag}-40000.json").read_bytes())
    path = d / "blocks" / f"{first}-40000-{k}.npz"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == panel["blocks"][k]["archive_sha"]
    )
    assert (
        panel["step"] == 40000
        and panel["spec"]["arm"] == "E"
        and panel["spec"]["seed"] == seed
        and not panel["adaptive"]
    )
    with np.load(path, allow_pickle=False) as archive:
        z = dict(archive)
    assert str(z["weight"]) == panel["sha"]
    offset = 0
    for i in range(10):
        r = panel["rows"][10 * k + i]
        assert r["seed"] == first + 10 * k + i == z["seeds"][i]
        n = int(z["lengths"][i])
        assert n == r["steps"] and z["hit"][i] == r["success"]
        assert (
            np.array_equal(z["replans"][i, :n], np.arange(n) % 8 == 0)
            and not z["replans"][i, n:].any()
        )
        s = z["state"][offset + i : offset + i + n + 1]
        a = z["action"][offset : offset + n]
        rgb = z["rgb"][offset + i : offset + i + n + 1]
        assert len(a) == n and len(s) == len(rgb) == n + 1
        assert (
            r["coverage"] == max(z["coverage"][offset : offset + n])
            and abs(r["coverage"] - max(s[1:, 8])) < 1e-12
        )
        assert (r["success"] and s[-1, 8] > 0.95) or (
            not r["success"] and n == 300 and s[-1, 8] <= 0.95
        )
        offset += n
        yield r, s, a, rgb
    assert offset == len(z["action"])


def rgbnow(env):
    return env.unwrapped._render(visualize=False)


def check_prefix(env, scene, act, s, imgs, end, allstates):
    o, info = env.reset(seed=scene)
    states = [state_row(env, info, env.unwrapped._get_coverage())]
    for j in range(end):
        o, hitrew, hit, tr, info = env.step(act[j])
        assert not (hit or tr) or j + 1 == len(act)
        if allstates:
            states.append(state_row(env, info, info["coverage"]))
    if allstates:
        np.testing.assert_allclose(states, s, rtol=0, atol=1e-9)
    elif end:
        np.testing.assert_allclose(
            state_row(env, info, info["coverage"]), s[end], rtol=0, atol=1e-9
        )
    assert np.array_equal(rgbnow(env), imgs[end])


def takeover(env, scene, a, s, imgs, t):
    if t is None or t >= len(a):
        return None
    check_prefix(env, scene, a, s, imgs, t, False)
    c = expert.Rules()
    modes = []
    for k in range(t, 300):
        action = c.act(rgbnow(env))
        modes.append(c.state)
        _, _, win, tr, info = env.step(action)
        if win or tr:
            break
    assert win or k == 299
    return dict(
        start=int(t),
        steps=k + 1 - int(t),
        first=modes[0],
        hit=bool(win),
        final=float(info["coverage"]),
        orig=float(s[t, 8]),
    )


def rgb_err(img):
    c, u, _ = expert.measure(img)
    if c is None:
        return math.inf
    return math.hypot(abs(expert.GOAL - c), expert.LENGTH * np.angle(expert.GOAL_U / u))


def run(block):
    seed, first, k = block
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    res = []
    for r, s, a, imgs in data(*block):
        scene, n = r["seed"], len(a)
        check_prefix(env, scene, a, s, imgs, n, True)
        # All nonterminal visits, independent of eventual result. Coverage used as an oracle in two diagnostics.
        t = r["first90"]
        assert (t is None and not r["reach90"]) or t == np.flatnonzero(s[1:, 8] >= 0.9)[
            0
        ] + 1
        # Deployable diagnostic uses only the measured image at actual replanning boundaries.
        b = next((j for j in range(0, n, 8) if rgb_err(imgs[j]) < 9.0), None)
        # First scheduled decision at/after crossing, even if the overlap has since fallen.
        u = None if t is None else (t + 7) // 8 * 8
        forks = {}
        for point in (t, u, b):
            if point is not None and point < n and point not in forks:
                forks[point] = takeover(env, scene, a, s, imgs, point)
        entry = None
        if t is not None and t < n:
            entry = dict(
                phase=t % 8,
                same_block_lost=bool((s[t + 1 : min(u, n) + 1, 8] < 0.9).any()),
                after8=float(s[min(t + 8, n), 8]),
                lost8=bool((s[t + 1 : min(t + 8, n) + 1, 8] < 0.9).any()),
            )
        res.append(
            dict(
                seed=seed,
                panel=first,
                row=r,
                entry=entry,
                oracle=forks.get(t),
                boundary=forks.get(u),
                visual=forks.get(b),
            )
        )
    env.close()
    return res


if __name__ == "__main__":
    t = time.monotonic()
    jobs = [(a, b, k) for a in (1000, 2000) for b in (1000, 73000) for k in range(10)]
    res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, x in enumerate(ex.map(run, jobs)):
            res += x
            if i % 5 == 0:
                print(i + 1, round(time.monotonic() - t, 2), flush=True)
    assert len(res) == 400
    with Path("fork400.json").open("x") as out:
        json.dump(res, out, allow_nan=False)
    print(
        "Verified",
        len(res),
        sum(i["row"]["steps"] for i in res),
        round(time.monotonic() - t, 2),
        flush=True,
    )
