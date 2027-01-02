"""Continue the mixed JEPA checkpoint with auditable camera distance variation."""

import argparse
from pathlib import Path
import torch
import json
import curate
import balanced
import tune
import optics
from distance import move, fixed_f, audit
from bank import atomic_json, sha
from studio import draw, render

original_ok = optics.camera_ok
original_check = curate.check


def range_camera(p):
    if p.shape[1] == 7:
        return original_ok(p)
    assert p.shape[1] == 3
    # Retain prior pose, lens, exposure, continuity and colour constraints.
    # Only the old fixed D and fixed scale checks are replaced.
    neutral = p.clone()
    neutral[..., 3] = 4.5
    neutral[..., 12] = 0.97
    angle, light, temporal = original_ok(neutral)
    d, z = p[..., 3], p[..., 12]
    valid = (
        (d >= 2.93)
        & (d <= 7.29)
        & (z >= 0.67)
        & (z <= 1.22)
        & (d * z > 3.21)
        & (d * z < 5.49)
    ).all(1)
    smooth = (d.diff(dim=1).abs().amax(1) < 0.117) & (
        d.diff(n=2, dim=1).abs().amax(1) < 0.015
    )
    return angle & valid, light, temporal & smooth & fixed_f(p)


def check(s, p, rgb):
    flags = original_check(s, p, rgb)
    # Subject and edge constraints are inherited from the stricter prior test.
    # The unrendered goal also stays on the visible part of the tabletop.
    # Project via actual extrinsics, independent of pixel reproduction checks.
    if p.shape[1] == 3:
        good = flags["optics"] & flags["finite"]
        r = torch.zeros_like(good)
        if good.any():
            stats = audit(s[good].flatten(0, 1), p[good].flatten(0, 1))
            r[good] = ~stats.reshape(-1, 3, 4).any((1, 2))
        flags["frame_bounds"] = r
    return flags


def trajectory(u, t):
    # Prior camera orbits, plus near-normal and stationary mountings.
    # Each camera has a fixed intrinsic focal length for the complete clip.
    p = optics.paths(u, t)
    top = u[:, 15] < -0.55
    p[top, :, :3] *= 0.13
    p[top, :, 4:7] *= 0.33
    p[top & (u[:, 15] < -0.81), :, :3] = 0
    p[top & (u[:, 15] < -0.81), :, 4:7] = 0
    # Independent, reproducible distance draws. Some fixed, others smoothed.
    w = draw(len(u))
    phase = torch.pi * w[:, :1] + (0.067 + 0.015 * w[:, 1:2]) * t
    r = torch.where(
        w[:, 2:3] < -0.2, 1.095 + 0.245 * w[:, 3:4], 1.095 + 0.245 * phase.sin()
    )
    r = torch.where(w[:, 4:5] < -0.65, torch.ones_like(r), r)
    return move(p, r)


def tests():
    torch.manual_seed(77002)
    s = (
        torch.tensor([230.0, 235.0, 0.3, 312.0, 226.0], device="cuda")
        .expand(192, 3, -1)
        .clone()
    )
    p = trajectory(draw(len(s)), torch.arange(-2, 1, device="cuda")[None])
    x = render(s, p)
    ok = optics.passed(check(s, p, x))
    assert int(ok.sum()) >= 120
    s, p, x = s[ok][:10].clone(), p[ok][:10].clone(), x[ok][:10].clone()
    p[0, 2, 3] *= 1.005  # same zoom coefficient but changing focal length
    p[1, 1, 12] *= 0.99
    p[2, 1] = move(p[2, 1], 1.25)  # camera teleports
    p[3, :, 12] = 1.45
    p[4, :, 6] = -0.21
    p[5, 2, 7:10] *= 0.72
    s[6, :, 0] = 540.0
    x = render(s, p)
    x[7, 1] = 0
    x[8, 2] = 255
    x[9, 0] = x[9, 0].flip(0)
    flags = optics.passed(check(s, p, x))
    assert not flags.any(), flags
    print("rejected faults", len(flags), flush=True)


def run(base, branches, clips, folder, root):
    torch.set_num_threads(1)
    optics.camera_ok = range_camera
    curate.check = check
    curate.paths = trajectory
    tests()
    extra = {
        f: sha(Path(__file__).parent / (f + ".py")) for f in ["fit_range", "distance"]
    }
    manifest = folder / "accepted.json"
    if not manifest.exists():
        balanced.run(base, branches, clips, folder)
        m = json.loads(manifest.read_text())
        m["distance_audit"] = extra
        atomic_json(manifest, m)
    m = json.loads(manifest.read_text())
    assert (
        m["distance_audit"] == extra
        and m["branches"] == sha(branches)
        and m["clips"] == sha(clips)
    )
    assert m["contact"]["raw"] == m["replay"]["raw"] == 24576
    assert m["contact"]["examined_frames"] + m["replay"]["examined_frames"] == 1327104
    tune.fit(base, folder, root, 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["base", "branches", "clips", "folder", "root"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
