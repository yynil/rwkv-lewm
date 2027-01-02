"""Gym PushT camera dolly. Render from new camera centers at fixed focal length."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
import paired
import bench
from optics import geometry, project
from studio import render
from bank import atomic_json


def move(p, r):
    v = p.clone()
    v[..., 3] = p[..., 3] * r
    v[..., 12] = p[..., 12] / r
    return v


def fixed_f(p):
    q = p[..., 3] * p[..., 12]
    return (q - q[..., :1]).abs().amax(-1) < 2e-6


def settings(first, n, kind):
    if kind.startswith("flat"):
        # Identical centered pinhole, matte table, fixed light and pitch in all arms.
        base = torch.tensor(
            [0, 0, 0, 4.5, 0, 0, 0, 0.84, 0.84, 0.84, 0, 0, 0.97], device="cuda"
        )
        p = base.expand(n, 1, 301, 13)
        ratio = float(kind[4:]) / 100
    else:
        p = bench.calibrated(first, n, "orbit")
        assert kind in ("locked", "travel")
        if kind == "locked":
            ratio = 1.0
        else:
            phase = torch.tensor(
                [
                    np.random.default_rng(i + 32000000).uniform(0, 2 * np.pi)
                    for i in range(first, first + n)
                ],
                device="cuda",
                dtype=torch.float32,
            )
            ratio = 1.075 + 0.175 * torch.sin(
                phase[:, None, None] + torch.arange(301, device="cuda") * torch.pi / 40
            )
    q = move(p, ratio)
    assert fixed_f(q).all() and torch.allclose(
        q[..., 3] * q[..., 12], p[..., 3] * p[..., 12], atol=2e-6, rtol=0
    )
    return q


def audit(s, p):
    # Measured by an independent forward projection. Use full sensor and,
    # separately, a two pixel margin. Bounds do not test self-occlusion.
    uv, margin, valid = geometry(s, p)
    assert valid.all()
    t = uv[:, [*range(8), *range(30, 38)]].abs().amax((1, 2))
    hand = uv[:, [*range(13, 29), *range(43, 59)]].abs().amax((1, 2))
    goal = torch.tensor(
        [
            [-60, 0],
            [60, 0],
            [60, 30],
            [15, 30],
            [15, 120],
            [-15, 120],
            [-15, 30],
            [-60, 30],
        ],
        device=s.device,
        dtype=s.dtype,
    )
    goal = (
        goal
        @ torch.tensor([[1, 1], [-1, 1]], device=s.device, dtype=s.dtype)
        / (2**0.5)
        + 256
    )
    goal = torch.cat((goal, torch.zeros_like(goal[:, :1])), 1)[None].expand(
        len(s), -1, -1
    )
    g, depth, resid = project(goal, p)
    assert (depth > 1).all() and (resid < 1e-4).all()
    return torch.stack((t >= 1, hand >= 1, g.abs().amax((1, 2)) >= 1, ~margin), 1)


class Observations:
    def __init__(self):
        self.rows = []
        self.count = 0
        self.ranges = [255, 0]

    def __call__(self, states, params, i, active, kind, dual, drop):
        assert not drop and dual == (params.shape[1] == 2)
        v = params.shape[1]
        p = params[active, :, i]
        s = torch.tensor(states, device="cuda", dtype=torch.float32)[:, None].expand(
            -1, v, -1
        )
        x = render(s, p, goal=False).cpu().numpy()
        self.ranges = [
            min(self.ranges[0], int(x.min())),
            max(self.ranges[1], int(x.max())),
        ]
        if i == 0:
            self.offset = self.count
            self.count += len(active)
        self.rows.append((np.asarray(active) + self.offset, s, p))
        return x if dual else x[:, 0]

    def stats(self):
        ids = np.concatenate([row[0] for row in self.rows])
        v = self.rows[0][2].shape[1]
        s, p = (torch.cat([q[j] for q in self.rows]).flatten(0, 1) for j in [1, 2])
        tests = (
            torch.cat(
                [audit(w, c) for w, c in zip(s.split(4096), p.split(4096), strict=True)]
            )
            .view(-1, v, 4)
            .cpu()
            .numpy()
        )
        assert self.ranges[0] > 0 and self.ranges[1] < 255
        assert self.count == len(np.unique(ids))
        clipped = tests[:, :, :2].any(2)
        return dict(
            pixel_range=self.ranges,
            steps=len(ids),
            n=self.count,
            views=v,
            out_T=int(tests[:, :, 0].sum()),
            out_hand=int(tests[:, :, 1].sum()),
            out_goal_plane=int(tests[:, :, 2].sum()),
            views_near_edge=int(tests[:, :, 3].sum()),
            any_out=np.unique(ids[clipped.any(1)]).tolist(),
            no_full_view=np.unique(ids[clipped.all(1)]).tolist(),
            border=np.unique(ids[tests[:, :, 3].any(1)]).tolist(),
        )


class Rules:
    """Pass the same RGB array to the unmodified 260-line controller."""

    def __init__(self):
        import expert
        import inspect
        import cv2

        cv2.setNumThreads(1)
        assert len(inspect.getsource(expert).splitlines()) == 260
        self.expert = expert

    def send(self, message):
        ids, x = message
        if ids is None:
            self.a = [self.expert.Rules() for _ in range(x)]
            return
        assert x.shape == (len(ids), 96, 96, 3)
        self.value = np.stack([self.a[i].act(t) for i, t in zip(ids, x, strict=True)])
        self.obs = np.asarray(
            [
                [c.real, c.imag, u.real, u.imag, p.real, p.imag]
                for c, u, p in map(self.expert.measure, x)
            ]
        )

    def recv(self):
        return self.value, self.obs


def run(root, out, n, first, modes, rules=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    paired.eyes = settings
    for kind in modes:
        cap = Observations()
        paired.observe = cap
        mode = kind + ("_one" if kind.startswith("flat") else "_two")
        if rules:
            assert mode.endswith("one")
            rr, ee = paired.run(Rules(), first, n, mode)
            h, steps, peak, reached, slip = np.asarray(rr).T
            panel = dict(
                n=n,
                first=first,
                model="rules",
                success=int(h.sum()),
                pose_mae=ee.mean(0).tolist(),
                mean_steps=float(steps.mean()),
                peak=float(peak.mean()),
                reach90=int(reached.sum()),
                regress=int(slip.sum()),
                failures=[
                    dict(seed=first + int(i), peak=float(peak[i]))
                    for i in np.where(h == 0)[0]
                ],
            )
            atomic_json(out / (mode + ".json"), panel)
        else:
            paired.main(root, out, n, first, [mode], "late")
            panel = json.loads((out / (mode + ".json")).read_text())
        obs = cap.stats()
        assert obs["n"] == n and round(panel["mean_steps"] * n) == obs["steps"]
        ok = set(range(n)) - set(e["seed"] - first for e in panel["failures"])
        seen = set(range(n)) - set(obs["any_out"])
        obs.update(clear_n=len(seen), clear_success=len(ok & seen))
        print(
            mode,
            panel["success"],
            obs["clear_success"],
            obs["clear_n"],
            "out T,p,G",
            obs["out_T"],
            obs["out_hand"],
            obs["out_goal_plane"],
            flush=True,
        )
        atomic_json(out / (mode + "-visibility.json"), obs)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--first", type=int, default=42000000)
    a.add_argument("--n", type=int, default=100)
    a.add_argument(
        "--modes",
        nargs="+",
        default="flat100 flat095 flat105 flat090 flat110 flat125".split(),
    )
    a.add_argument("--rules", action="store_true")
    run(**vars(a.parse_args()))
