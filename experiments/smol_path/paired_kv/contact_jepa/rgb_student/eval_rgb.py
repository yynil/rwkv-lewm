"""Closed-loop protocol. Simulator and renderer run outside the RGB-only policy process."""

import argparse
import time
import multiprocessing as mp
from pathlib import Path
import numpy as np
from policy import serve
from bank import atomic_json, sha

MODES = [
    "stock",
    "stock_lighting",
    "stock_shift",
    "stock_rotation",
    "stock_tilt",
    "stock_mixed",
    "base",
    "mixed",
    "stock_oblique",
    "stock_steep",
    "stock_beyond",
    "stock_stress",
]
EXTRA = ["shift", "rotation", "tilt", "lighting", "beyond"]
EXTRA += ["legacy_" + k for k in ("x1", "x2", "rot5", "rot15", "varied")]


VIDEO = [
    "video_" + s for s in ("pinhole", "barrel", "cushion", "moving", "unseen", "goal")
]
STYLE = ("warm", "cool", "background", "mix", "novel", "jpeg")
HIRES = ("hires", "hiresjpeg")
VIDEO += ["video_" + k for k in (*STYLE, *HIRES)]
EXTRA += VIDEO


def oblique(img, params, coords, steep):
    # Unseen foreshortening from a pinhole camera viewing a flat table.
    import torch
    from torch.nn import functional as F
    from viewnet import apply, invert

    a = params[:, 0] * torch.pi
    v = torch.stack([a.cos(), a.sin()], 1)
    angle = (
        (25 + 10 * params[:, 1].abs()) if steep else (10 + 5 * params[:, 1].abs())
    ) * (torch.pi / 180)
    H = torch.eye(3, device=img.device).expand(len(v), 3, 3).clone()
    H[:, :2, :2] += (angle.cos() - 1)[:, None, None] * v[:, None, :] * v[:, :, None]
    H[:, 2, :2] = (angle.sin() / 4)[:, None] * v
    src = apply(invert(H), coords.expand(len(v), -1, -1, -1))
    canvas = F.grid_sample(
        img.permute(0, 3, 1, 2).float() - 255, src, align_corners=False
    )
    return (canvas + 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1)


def scene(seed, stock):
    from gymnasium import make
    import gym_pusht  # noqa: F401
    from gym_pusht.envs.pymunk_override import DrawOptions
    import pygame

    env = make("gym_pusht/PushT-v0", obs_type="pixels")
    assert env.spec.max_episode_steps == 300
    if not stock:
        raw = env.unwrapped

        def blank():
            canvas = pygame.Surface((512, 512))
            canvas.fill((255, 255, 255))
            raw.space.debug_draw(DrawOptions(canvas))
            return canvas

        raw._draw = blank
    obs, info = env.reset(seed=seed)
    return env, obs, info


def physical(info):
    x, y, t = info["block_pose"]
    u = np.exp(1j * t)
    c = x + y * 1j + 45j * u
    return [c.real, c.imag, u.real, u.imag, *info["pos_agent"]]


def block(conn, mode, first, n):
    import torch
    from augment import generate
    from viewnet import grid

    video = mode in VIDEO
    if video:
        from studio import render, cameras

        paths = torch.tensor(
            np.stack(
                [
                    np.random.default_rng(8100000 + s).uniform(-1, 1, 16)
                    for s in range(first, first + n)
                ]
            ),
            device="cuda",
            dtype=torch.float32,
        )
        kind = mode.removeprefix("video_")
        if kind in (*STYLE, *HIRES):
            from looks import parameters, compressed

            profile = torch.tensor(
                np.stack(
                    [
                        np.random.default_rng(5800000 + s).uniform(-1, 1, 16)
                        for s in range(first, first + n)
                    ]
                ),
                device="cuda",
                dtype=torch.float32,
            )
        video_state = []
    legacy = mode.startswith("legacy_")
    if legacy:
        # Previous CAMERA.md changes only the rendered pixels, outside inference.
        from camera import affine, pose_for, warp

        matrices = [
            affine(*pose_for(mode.removeprefix("legacy_"), s))
            for s in range(first, first + n)
        ]
    stock = legacy or mode == "stock" or mode.startswith("stock_")
    mode = mode.removeprefix("stock_")
    env = []
    rgb = []
    state = []
    for seed in range(first, first + n):
        s, x, info = scene(seed, stock)
        env.append(s)
        rgb.append(x)
        state.append(physical(info))
        if video:
            video_state.append([*info["block_pose"], *info["pos_agent"]])
    profiles = np.stack(
        [
            np.random.default_rng(7000000 + s).uniform(-1, 1, 13)
            for s in range(first, first + n)
        ]
    )
    if mode == "beyond":
        profiles[:, :5] = np.sign(profiles[:, :5]) * (
            1.08 + 0.24 * np.abs(profiles[:, :5])
        )
    if mode == "stress":
        profiles[:, :5] = np.sign(profiles[:, :5]) * (
            1.6 + 0.4 * np.abs(profiles[:, :5])
        )
    params = torch.as_tensor(profiles, device="cuda", dtype=torch.float32)
    coords = grid().cuda()
    conn.send((None, n))
    pending = list(range(n))
    covers = [[] for _ in pending]
    hits = np.zeros(n, dtype=bool)
    errors = []
    while pending:
        img = np.stack([rgb[i] for i in pending])
        if video:
            world = torch.tensor(
                [video_state[i] for i in pending], device="cuda", dtype=torch.float32
            )
            steps = torch.tensor(
                [len(covers[i]) for i in pending], device="cuda", dtype=torch.float32
            )
            params3 = cameras(
                paths[pending],
                steps,
                "moving" if kind == "goal" or kind in (*STYLE, *HIRES) else kind,
            )[:, 0]
            style = (
                parameters(profile[pending], steps, "novel" if kind in HIRES else kind)[
                    :, 0
                ]
                if kind in (*STYLE, *HIRES)
                else None
            )
            img = (
                render(
                    world,
                    params3,
                    goal=kind == "goal",
                    style=style,
                    side=384 if kind in HIRES else 96,
                )
                .cpu()
                .numpy()
            )
            if kind in ("jpeg", "hiresjpeg"):
                img = compressed(img)
            if kind in HIRES:
                from PIL import Image

                img = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(t).resize(
                                (96, 96), resample=Image.Resampling.BOX
                            )
                        )
                        for t in img
                    ]
                )
        elif legacy:
            img = np.stack([warp(rgb[i], matrices[i]) for i in pending])
        elif mode in ("oblique", "steep"):
            img = (
                oblique(
                    torch.as_tensor(img, device="cuda"),
                    params[pending],
                    coords,
                    mode == "steep",
                )
                .contiguous()
                .cpu()
                .numpy()
            )
        elif mode not in ("base", "stock"):
            img = (
                generate(
                    torch.as_tensor(img, device="cuda"),
                    params[pending],
                    coords,
                    "mixed" if mode in ("beyond", "stress") else mode,
                )[0]
                .contiguous()
                .cpu()
                .numpy()
            )
        conn.send((pending, img))
        cmd, poses = conn.recv()
        # One-way audit only. No physics, ground truth, score or warp goes to the model.
        delta = np.asarray([state[i] for i in pending]) - poses
        e = np.linalg.norm(delta.reshape(-1, 3, 2), axis=-1)
        e[:, 1] = np.arcsin(np.clip(e[:, 1] / 2, 0, 1)) * 360 / np.pi
        errors.append(e)
        nxt = []
        for i, action in zip(pending, cmd, strict=True):
            assert env[i].action_space.contains(action)
            rgb[i], _, done, cut, info = env[i].step(action)
            state[i] = physical(info)
            if video:
                video_state[i] = [*info["block_pose"], *info["pos_agent"]]
            covers[i].append(float(info["coverage"]))
            assert done == info["is_success"] == (covers[i][-1] > 0.95)
            if done or cut:
                hits[i] = done
                env[i].close()
            else:
                nxt.append(i)
        pending = nxt
    rows = []
    for win, c in zip(hits, covers, strict=True):
        i = next((i for i, a in enumerate(c) if a >= 0.9), None)
        rows.append(
            [
                float(win),
                len(c),
                max(c),
                int(i is not None),
                int(i is not None and min(c[i:]) < 0.90),
            ]
        )
    return rows, np.concatenate(errors)


def panel(conn, mode, first, n):
    t = time.monotonic()
    rows = []
    errors = []
    for start in range(first, first + n, 100):
        rr, ee = block(conn, mode, start, min(100, n + first - start))
        rows.extend(rr)
        errors.append(ee)
    win, steps, peak, high, slip = np.asarray(rows).T
    e = np.concatenate(errors)
    return dict(
        first=first,
        n=n,
        success=int(win.sum()),
        failures=[
            dict(seed=first + int(i), peak=float(peak[i]))
            for i in np.flatnonzero(win == 0)
        ],
        mean_steps=float(steps.mean()),
        p95_steps=float(np.quantile(steps, 0.95)),
        reach90=int(high.sum()),
        regress=int(slip.sum()),
        peak=float(peak.mean()),
        pose_mae=e.mean(0).tolist(),
        pose_p95=np.quantile(e, 0.95, axis=0).tolist(),
        elapsed=time.monotonic() - t,
    )


def evaluate(args):
    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    worker = ctx.Process(target=serve, args=(child, args.encoder, args.world))
    worker.start()
    child.close()
    try:
        ok, signature = parent.recv()
        assert ok == "ready" and signature == sha(args.encoder)
        for mode in args.modes:
            rec = panel(parent, mode, args.first, args.n)
            rec.update(model=signature, mode=mode)
            print(mode, {k: v for k, v in rec.items() if k != "failures"}, flush=True)
            atomic_json(args.out / (mode + ".json"), rec)
    finally:
        if worker.is_alive():
            try:
                parent.send(None)
            except (BrokenPipeError, EOFError):
                pass
        parent.close()
        worker.join(timeout=20)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    assert worker.exitcode == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("encoder", type=Path)
    p.add_argument("world", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES + EXTRA, default=MODES)
    p.add_argument("--first", type=int, default=44000000)
    p.add_argument("--n", type=int, default=100)
    evaluate(p.parse_args())
