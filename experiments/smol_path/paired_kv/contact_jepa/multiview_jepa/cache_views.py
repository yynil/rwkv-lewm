"""Frozen video JEPA features from synchronized RGB views. The saved inputs never contain simulator coordinates."""

from pathlib import Path
import argparse
import time
import torch
import numpy as np
from studio import render, draw, cameras
from looks import parameters
from video_fit import Video
from train_view import save
from bank import sha


def data(clips, branches):
    with np.load(clips) as d:
        keep = d["seeds"] % 10 != 0
        old = (d["world"][keep], d["actions"][keep])
    with np.load(branches) as b:
        x, a, v = b["world"], b["cmd"], b["val"]
        assert np.all(x[:, :, :3] == x[:, 0:1, :3]) and np.all(
            a[:, :, :2] == a[:, 0:1, :2]
        )
    return [
        (torch.as_tensor(s, device="cuda"), torch.as_tensor(c, device="cuda"))
        for s, c in [(x[~v], a[~v]), (x[v], a[v]), (old[0][:, None], old[1][:, None])]
    ]


def render_history(x, n):
    b = len(x)
    t = torch.tensor([-2.0, -1.0, 0.0], device="cuda")[None].expand(b, -1)
    p = cameras(draw(b), t)
    if n == 0:
        p[:, :, 1] *= 0.42
        p[:, :, 6] *= 0.55
    look = parameters(draw(b), t, "train") if n >= 2 else None
    return render(x, p, style=look)


def render_future(x):
    b, f = x.shape[:2]
    t = torch.tensor([0, 1, 2, 4], device="cuda")[None].expand(b, -1)
    pp = cameras(draw(b), t)
    pp[:, :, 1] *= 0.52
    pp[:, :, 6] *= 0.56
    pp[:, :, 2] *= 0.7
    return render(x, pp[:, None].expand(-1, f, -1, -1))


@torch.no_grad()
def encode(m, images):
    flat = images.flatten(0, images.ndim - 4)
    zz = torch.cat([m.encoder(b)[1] for b in flat.split(448)])
    return zz.reshape(*images.shape[:-3], -1)


@torch.no_grad()
def build(m, s, a, num_views):
    past = []
    after = []
    for x in s.split(192):
        history = x[:, 0, :3]
        target = x[:, :, [2, 3, 4, 6]]
        past.append(
            torch.stack(
                [encode(m, render_history(history, j)) for j in range(num_views)], 1
            )
        )
        after.append(
            (encode(m, render_future(target)) + encode(m, render_future(target))) / 2.0
        )
    p = torch.cat(past)
    z = torch.cat(after)
    assert torch.isfinite(z).all() and torch.isfinite(p).all()
    return {"rgb": p.cpu(), "target": z.cpu(), "actions": a.cpu()}


def cache(clips, branches, base, out):
    torch.manual_seed(77500)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    model = Video().cuda().to(memory_format=torch.channels_last).eval()
    orig = torch.load(base, map_location="cpu", weights_only=True)
    model.load_state_dict(orig["model"])
    obj = dict(source=sha(base), branches=sha(branches), clips=sha(clips))
    for key, (s, a), views in zip(
        ("train", "test", "old"), data(clips, branches), (4, 4, 2)
    ):
        obj[key] = build(model, s, a, views)
        print(
            key,
            obj[key]["rgb"].shape,
            obj[key]["target"].shape,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    save(out, obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("clips", "branches", "base", "out"):
        p.add_argument(k, type=Path)
    cache(**vars(p.parse_args()))
