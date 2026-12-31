"""Compare the 8 logged commands, a fixed hold and a cold OpenCV controller.
All three use the same freshly initialized RGB-only rule after the eighth command.
Recreate the full prefix, preserving contacts, velocities and remaining time.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import expert
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
from reward import Scale, potential
from traces import state_row

cv2.setNumThreads(1)


def replay(env, seed, commands, expected):
    _, info = env.reset(seed=int(seed))
    for a in commands:
        _, _, hit, tr, info = env.step(a)
        assert not hit and not tr
    point = state_row(env, info, env.unwrapped._get_coverage())
    np.testing.assert_allclose(point, expected, atol=1e-9, rtol=0)


def rgb(env):
    return env.unwrapped._render(visualize=False)


def trial(env, z, ev, variant, detail=False):
    i, t = ev["i"], ev["t"]
    off = int(z["lengths"][:i].sum())
    n = int(z["lengths"][i])
    seq = z["action"][off : off + n]
    states = z["state"][off + i : off + i + n + 1]
    assert n > t + 8 and int(z["seeds"][i]) == ev["seed"]
    replay(env, ev["seed"], seq[:t], states[t])
    hold = states[t, 3:5].clip(0, 512).astype("float32")
    scale = Scale(**json.loads(str(z["scale"])))
    held = []
    act = []
    modes = []
    controller = expert.Rules()
    m0 = None
    for h in range(300 - t):
        if h == 8:
            controller = expert.Rules()
        if h < 8 and variant in ("O", "OS"):
            a = seq[t + h]
            mode = "logged"
        elif h < 8 and variant in ("H", "HS"):
            a = hold
            mode = "hold"
        elif h >= 8 and variant.endswith("S"):
            assert t + h < len(seq)
            a = seq[t + h]
            mode = "logged"
        else:
            a = controller.act(rgb(env))
            mode = controller.state
        if h == 8:
            m0 = mode
        _, _, hit, tr, info = env.step(a)
        assert bool(hit) == (info["coverage"] > 0.95)
        if h < 8 or detail:
            held.append(state_row(env, info, info["coverage"]))
            act.append(a)
            modes.append(mode)
        if hit or tr:
            break
    assert hit or h + t + 1 == 300
    j = min(h + 1, 8)
    block = np.array(held[:j])
    phi = potential(np.concatenate((states[: t + 1], block)), scale)
    r = float((1.0 if hit and h < 8 else phi[-1].sum()) - phi[t].sum())
    if variant in ("O", "OS"):
        assert j == 8 and abs(ev["r"] - r) < 1e-10
        np.testing.assert_allclose(block, states[t + 1 : t + 9], rtol=0, atol=1e-9)
        if variant == "OS":
            assert bool(hit) == ev["win"] and t + h + 1 == n
    out = {
        "hit": bool(hit),
        "steps": h + 1,
        "after8": float(block[-1, 8]),
        "r": r,
        "final": float(info["coverage"]),
        "mode": m0,
        "early": modes[:8] if variant == "R" else [],
    }
    if detail:
        out.update(
            state=np.vstack([states[t], held]).tolist(),
            cmd=np.array(act).tolist(),
            modes=modes,
        )
    return out


def evaluate(job):
    file, events, out, options = job
    if out.exists():
        rows = json.loads(out.read_text())
        assert [a["ev"] for a in rows] == events
        assert all(
            set(row["data"])
            == set(
                options + (["HS"] if "late" in row["ev"]["kind"] and not row["ev"]["win"] else [])
            )
            for row in rows
        )
        return len(rows)
    z = dict(np.load(file, allow_pickle=False))
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    assert env.spec.max_episode_steps == 300
    rows = []
    try:
        for ev in events:
            variants = options + (["HS"] if "late" in ev["kind"] and not ev["win"] else [])
            rows.append({"ev": ev, "data": {v: trial(env, z, ev, v) for v in variants}})
    finally:
        env.close()
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(rows, allow_nan=False))
    tmp.replace(out)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--scratch", default="scratch", type=Path)
    p.add_argument("--out", default="results", type=Path)
    p.add_argument("--kind", default="late,peak,harm,conflict,mix")
    p.add_argument("--variants", default="O,H,R")
    p.add_argument("-j", type=int, default=10)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    options = args.variants.split(",")
    kinds = set(args.kind.split(","))
    jobs = []
    for dataset in args.datasets:
        for x in json.loads(dataset.read_text()):
            evs = [ev for ev in x["events"] if kinds.intersection(ev["kind"])]
            if evs:
                key = evs[0]["batch"]
                jobs.append(
                    (
                        args.scratch / (key + ".npz"),
                        evs,
                        args.out / (key + ".json"),
                        options,
                    )
                )
    print("batches/events", len(jobs), sum(len(x[1]) for x in jobs), flush=True)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.j) as pool:
        n = 0
        for k, m in enumerate(pool.map(evaluate, jobs), 1):
            n += m
            if k == 1 or k % 20 == 0 or k == len(jobs):
                print(k, n, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
