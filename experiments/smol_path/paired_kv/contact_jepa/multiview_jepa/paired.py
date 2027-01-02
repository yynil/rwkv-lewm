"""Single and dual camera evaluation. Only a slot and one or two RGB frames cross the pipe."""

import argparse
import time
import os
import multiprocessing as mp
from pathlib import Path
import numpy as np
from bank import sha, atomic_json
from jeplan import serve
from eval_rgb import physical


def eyes(seed, n, kind):
    import torch

    def draws(offset):
        return torch.tensor(
            np.stack(
                [
                    np.random.default_rng(offset + s).uniform(-1, 1, 16)
                    for s in range(seed, seed + n)
                ]
            ),
            device="cuda",
            dtype=torch.float32,
        )

    cameras = torch.stack([draws(8100000), draws(12800000)], 1)
    profile = draws(5800000)
    return cameras, profile


def observe(states, settings, i, pending, kind, dual, drop):
    import torch
    from studio import cameras, render
    from looks import parameters

    paths, profile = settings
    n = len(states)
    views = 2 if dual else 1
    p = paths[pending, :views].reshape(n * views, 16)
    t = torch.full((n * views,), float(i), device="cuda")
    label = kind if kind in ("unseen", "cushion", "barrel", "pinhole") else "moving"
    params = cameras(p, t, label)[:, 0].reshape(n, views, 13)
    style = None
    if kind in ("mix", "novel"):
        style = parameters(profile[pending], t[:n], kind)[:, 0:1].expand(-1, views, -1)
    x = torch.tensor(states, dtype=torch.float32, device="cuda")[:, None].expand(
        -1, views, -1
    )
    rgb = render(x, params, goal=kind == "goal", style=style)
    if drop and 6 <= i < 18:
        rgb[:, 0] = 132
    return rgb.cpu().numpy() if dual else rgb[:, 0].cpu().numpy()


def run(conn, first, n, mode):
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    kind, variant = mode.split("_")
    dual = variant.startswith("two")
    drop = variant.endswith("drop")
    settings = eyes(first, n, kind)
    env = [gym.make("gym_pusht/PushT-v0", obs_type="state") for _ in range(n)]
    info = [e.reset(seed=first + i)[1] for i, e in enumerate(env)]
    history = [[] for _ in env]
    pending = list(range(n))
    success = np.zeros(n, dtype=bool)
    err = []
    conn.send((None, n))
    for step in range(300):
        states = [[*info[i]["block_pose"], *info[i]["pos_agent"]] for i in pending]
        frame = observe(states, settings, step, pending, kind, dual, drop)
        conn.send((pending, frame))
        act, est = conn.recv()
        actual = np.stack([physical(info[i]) for i in pending])
        delta = np.linalg.norm((actual - est).reshape(-1, 3, 2), axis=-1)
        delta[:, 1] = np.arcsin(np.minimum(1.0, delta[:, 1] * 0.5)) * 360 / np.pi
        err.append(delta)
        remain = []
        for i, a in zip(pending, act, strict=True):
            assert env[i].action_space.contains(a)
            _, _, done, cut, info[i] = env[i].step(a)
            cov = float(info[i]["coverage"])
            history[i].append(cov)
            assert done == info[i]["is_success"] == (cov > 0.95)
            if done or cut:
                env[i].close()
                success[i] = done
            else:
                remain.append(i)
        pending = remain
        if not pending:
            break
    assert not pending
    rows = []
    for hit, h in zip(success, history):
        when = next((j for j, c in enumerate(h) if c >= 0.9), None)
        rows.append(
            [
                int(hit),
                len(h),
                max(h),
                int(when is not None),
                int(when is not None and min(h[when:]) < 0.9),
            ]
        )
    return rows, np.concatenate(err)


def main(root, out, n, first, modes, planner):
    import torch

    torch.set_num_threads(1)
    os.environ["RGB_PLANNER"] = planner
    path = root / "last.pt"
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve, args=(child, path, root))
    worker.start()
    child.close()
    try:
        assert parent.recv() == ("ready", sha(path))
        for mode in modes:
            t = time.monotonic()
            rows = []
            errors = []
            for start in range(first, first + n, 100):
                r, e = run(parent, start, min(100, n + first - start), mode)
                rows += r
                errors.append(e)
            hit, steps, peak, reach, slip = np.asarray(rows).T
            ans = dict(
                first=first,
                n=n,
                mode=mode,
                planner=planner,
                model=sha(path),
                success=int(hit.sum()),
                mean_steps=float(steps.mean()),
                p95_steps=float(np.quantile(steps, 0.95)),
                peak=float(peak.mean()),
                reach90=int(reach.sum()),
                regress=int(slip.sum()),
                pose_mae=np.concatenate(errors).mean(0).tolist(),
                elapsed=time.monotonic() - t,
            )
            print(mode, ans["success"], ans["mean_steps"], ans["pose_mae"], flush=True)
            ans["failures"] = [
                dict(seed=first + int(i), peak=float(peak[i]))
                for i in np.flatnonzero(hit == 0)
            ]
            atomic_json(out / (mode + ".json"), ans)
    finally:
        if worker.is_alive():
            parent.send(None)
        parent.close()
        worker.join(20)
        if worker.is_alive():
            worker.terminate()
    assert worker.exitcode == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--first", type=int, default=50000000)
    p.add_argument("--n", type=int, default=100)
    p.add_argument(
        "--modes",
        nargs="+",
        default=[
            "moving_one",
            "moving_two",
            "mix_one",
            "mix_two",
            "novel_one",
            "novel_two",
            "mix_onedrop",
            "mix_twodrop",
            "unseen_one",
            "unseen_two",
        ],
    )
    p.add_argument(
        "--planner", choices=["online", "late", "table", "shuffle"], default="online"
    )
    main(**vars(p.parse_args()))
