"""Paired evaluation with physically constrained, continuously moving cameras.
Every assigned episode is scored. Visibility diagnostics never discard a rollout.
"""

from pathlib import Path
import argparse
import numpy as np
import torch
import paired
from optics import paths, camera_ok, geometry
from studio import render
from bank import atomic_json


def calibrated(first, n, kind):
    assert kind == "orbit"
    u = paired_draw(first, n).flatten(0, 1)
    u[:, 11] = -1
    u[:, 7] *= 0.84
    u[:, 12:14] *= 0.64
    cam = paths(u, torch.arange(301, device="cuda")[None])
    # Exposure bound over all channels of every material including the brightest
    # background and the corners of the sensor. No scene-dependent adjustments.
    assert (
        cam[:, :, 7:10].amax(-1) * (1 + cam[:, :, 10:12].abs().sum(-1)) * 249 < 254.5
    ).all()
    assert all(s.all() for s in camera_ok(cam))
    return cam.reshape(n, 2, 301, 13)


def paired_draw(first, n):
    streams = [
        np.random.default_rng(s + off).uniform(-1, 1, 16)
        for s in range(first, first + n)
        for off in (15700000, 21400000)
    ]
    return torch.as_tensor(
        np.stack(streams).reshape(n, 2, 16), device="cuda", dtype=torch.float32
    )


def frame(states, params, i, active, kind, dual, drop):
    assert dual and not drop and kind == "orbit"
    s = torch.tensor(states, device="cuda", dtype=torch.float32)[:, None].expand(
        -1, 2, -1
    )
    p = params[active, :, i]
    return render(s, p).cpu().numpy()


def run(root, out, n, first):
    stats = []
    trace = []

    def instrument(*args):
        x = frame(*args)
        states, params, i, active = args[:4]
        if i == 0:
            trace.append(dict(n=len(active), edge=set()))
        stats.append(
            (
                len(trace) - 1,
                active,
                torch.tensor(states, device="cuda", dtype=torch.float32),
                params[active, :, i],
                (x.max(), x.min()),
            )
        )
        return x

    paired.eyes = calibrated
    paired.observe = instrument
    paired.main(root, out, n, first, ["orbit_two"], "late")
    data = torch.cat([s[2] for s in stats]).repeat_interleave(2, 0)
    cameras = torch.cat([s[3] for s in stats]).flatten(0, 1)
    assert all(v[4][0] < 255 and v[4][1] > 0 for v in stats)
    seen = []
    for s, p in zip(data.split(4096), cameras.split(4096), strict=True):
        _, visible, optics = geometry(s, p)
        assert optics.all()
        seen.append(visible.view(-1, 2))
    vis = torch.cat(seen).cpu().numpy()
    total = 0
    for k, idx, *_ in stats:
        trace[k]["edge"].update(
            np.array(idx)[~vis[total : total + len(idx)].all(1)].tolist()
        )
        total += len(idx)
    assert total == len(vis) and sum(x["n"] for x in trace) == n
    detail = dict(
        n=n,
        first=first,
        observed_steps=len(vis),
        near_edge_episodes=sum(len(x["edge"]) for x in trace),
        near_edge_one_or_both=int((~vis.all(1)).sum()),
        near_edge_both=int((~vis.any(1)).sum()),
        pixel_range=[
            int(min(v[4][1] for v in stats)),
            int(max(v[4][0] for v in stats)),
        ],
        observed_tilt=[
            float(cameras[:, 1].rad2deg().min()),
            float(cameras[:, 1].rad2deg().max()),
        ],
    )
    print(detail)
    atomic_json(out / "optical_check.json", detail)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", type=int, default=52000000)
    p.add_argument("--n", type=int, default=500)
    run(**vars(p.parse_args()))
