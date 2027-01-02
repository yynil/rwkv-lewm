"""Build a fail-closed paired RGB dataset. Every observation and target is audited."""

import argparse
import time
import os
from pathlib import Path
import torch
import numpy as np
from studio import draw, render, targets
from bank import sha, atomic_json
from jeplan import load_net
from optics import paths, reference, check, passed


def audited(s, p):
    x = render(s, p)
    flags = check(s, p, x)
    # Reject any damage after rendering, including one bad pixel. The independent
    # angular, brightness and forward projection checks cover the camera model.
    flags["replay"] = (x == render(s, p)).all((1, 2, 3, 4))
    return x, flags


def category(teacher, world, commands, name, out):
    branches = world.shape[1]
    t = torch.arange(-2, 1, device="cuda")[None]
    counts = {}
    kept = 0
    start = time.monotonic()
    size = min(len(world), 24576)
    rgb = torch.empty(size, 3, 2, 96, 96, 3, dtype=torch.uint8)
    samples = []
    incl = []
    # Audit every row before emitting it, never patch invalid frames.
    for i in range(0, len(world), 128):
        x = torch.from_numpy(world[i : i + 128]).float().cuda()
        a = torch.from_numpy(commands[i : i + 128]).float().cuda()
        b = len(x)
        assert (x[:, :, :3] == x[:, 0:1, :3]).all() and (
            a[:, :, :2] == a[:, 0:1, :2]
        ).all()
        cfg = paths(draw(b * 2), t)
        past = x[:, 0, :3].repeat_interleave(2, 0)
        views, tests = audited(past, cfg)
        # The reference sees the same history and all four future frames of every branch.
        ref = reference(b * branches, 7)
        imgs, checks = audited(x.flatten(0, 1), ref)
        valid = {f"camera_{k}": v.reshape(b, 2).all(1) for k, v in tests.items()}
        valid.update(
            {f"teacher_{k}": v.reshape(b, branches).all(1) for k, v in checks.items()}
        )
        valid["command"] = (
            a.isfinite().all((1, 2, 3))
            & (a >= 0).all((1, 2, 3))
            & (a <= 512).all((1, 2, 3))
        )
        ok = passed(valid)
        for key, v in valid.items():
            counts[key] = counts.get(key, 0) + (~v).long().sum()
        sel = torch.where(ok)[0]
        k = len(sel)
        if not k:
            continue
        obs = views.reshape(b, 2, 3, 96, 96, 3).transpose(1, 2)[sel]
        cam = cfg.reshape(b, 2, 3, 13).transpose(1, 2)[sel]
        teacher_x = imgs.reshape(b, branches, 7, 96, 96, 3)[sel]
        # The first three frames are shared by construction.
        images = torch.cat(
            [teacher_x[:, 0, :3], teacher_x[:, :, [3, 4, 6]].flatten(1, 2)], 1
        )
        teacher_out = [teacher.encoder(f)[:2] for f in images.flatten(0, 1).split(384)]
        pose, z = (
            torch.cat(parts).reshape(k, 3 + 3 * branches, -1)
            for parts in zip(*teacher_out)
        )
        assert torch.isfinite(z).all() and torch.isfinite(pose).all()
        rgb[kept : kept + k].copy_(obs)
        samples.append(
            dict(
                id=(i + sel).cpu(),
                cmd=a[sel].cpu(),
                cam=targets(cam).cpu(),
                pose=pose[:, :3].cpu(),
                z=z[:, :3].cpu(),
                future=z[:, 3:].view(k, branches, 3, 192).cpu(),
            )
        )
        incl.append(
            torch.stack(
                [cam[:, :, :, 1].rad2deg(), cam[:, :, :, 6], cam[:, :, :, 8]], -1
            )
            .reshape(-1, 3)
            .cpu()
        )
        kept += k
        if i % 4096 == 0:
            print(name, i, kept, round(time.monotonic() - start, 2), flush=True)
    stats = torch.cat(incl)
    obj = {key: torch.cat([row[key] for row in samples]) for key in samples[0]}
    assert len(obj["id"].unique()) == kept and kept > 1000
    report = dict(
        raw=len(world),
        kept=kept,
        rejected=len(world) - kept,
        branches=branches,
        examined_frames=len(world) * (6 + 7 * branches),
        reasons={k: int(v) for k, v in counts.items()},
        min_tilt_k_gain=stats.amin(0).tolist(),
        max_tilt_k_gain=stats.amax(0).tolist(),
        steep_fraction=float((stats[:, 0] > 37).float().mean()),
    )
    path = out / (name + ".pt")
    with path.with_suffix(".part").open("wb") as f:
        # clone strips the unused uninitialized tail, including all rejected samples
        torch.save(dict(rgb=rgb[:kept].clone(), **obj), f)
    os.replace(path.with_suffix(".part"), path)
    report["hash"] = sha(path)
    print(name, report, flush=True)
    return report


@torch.inference_mode()
def build(base, branches, clips, out):
    out.mkdir(exist_ok=True, parents=True)
    assert not (out / "accepted.json").exists()
    torch.set_num_threads(1)
    torch.manual_seed(553712)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_net(base)
    result = dict(
        seed=553712,
        base=sha(base),
        branches=sha(branches),
        clips=sha(clips),
        optics=sha(Path(__file__).with_name("optics.py")),
        curate=sha(Path(__file__)),
    )
    with np.load(branches) as d:
        keep = ~d["val"]
        result["contact"] = category(
            model, d["world"][keep], d["cmd"][keep], "contact", out
        )
    with np.load(clips) as d:
        keep = np.random.default_rng(553714).permutation(
            np.flatnonzero(d["seeds"] % 10 != 0)
        )[:24576]
        result["replay"] = category(
            model, d["world"][keep, None], d["actions"][keep, None], "replay", out
        )
    atomic_json(out / "accepted.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "branches", "clips", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
