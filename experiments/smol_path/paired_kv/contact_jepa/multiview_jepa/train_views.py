"""Two independently moving RGB views, a frozen reference view and action-conditioned future JEPA targets."""

import argparse
from pathlib import Path
import time
import math
import numpy as np
import torch
from torch.nn import functional as F
from multi import Stereo
from video_fit import Video
from looks import parameters
from studio import cameras, render, draw
from bank import sha, atomic_json
from train_view import save
from train_dynamics import forward, err


def pair(x, wide=False):
    b = len(x)
    t = torch.arange(-2, 1, device="cuda")[None].expand(2 * b, -1)
    r = draw(2 * b)
    if wide:
        # Stretch the upper 40% of the tilt distribution, not the evaluation generator.
        # Preserve the joint sequence of random draws for the matched narrow run.
        r[:, 1] = r[:, 1] + (r[:, 1] - 0.2).relu() * 0.94
        r[:, 6] *= 1 + 0.55 * (r[:, 1] > 0.20).float()
    cam = cameras(r, t)
    profile = parameters(draw(2 * b), t, "train")
    imgs = render(x.repeat_interleave(2, dim=0), cam, style=profile)
    # Sensor dropout and a partial frame obstruction are independent of the scene.
    coord = (torch.arange(96, device="cuda") + 0.5) / 96
    mode = torch.rand(b, device="cuda")
    side = (torch.rand(b, device="cuda") < 0.5).long()
    width = torch.where(
        mode < 0.06,
        1.0,
        torch.where(mode < 0.19, torch.rand(b, device="cuda") * 0.55 + 0.15, 0.0),
    )
    window = coord[None, :] < width[:, None]
    window = torch.where(torch.rand(b, 1, device="cuda") < 0.5, window, window.flip(1))
    p = torch.arange(b, device="cuda") * 2 + side
    imgs[p] = torch.where(
        window[:, None, None, :, None],
        torch.full((), 132, dtype=imgs.dtype, device="cuda"),
        imgs[p],
    )
    return imgs.reshape(b, 2, 3, 96, 96, 3).transpose(1, 2)


def training_step(m, teacher, src, idx, old, idx_old, static, check, wide=False):
    x = torch.cat([src["x"][idx], old["x"][idx_old]])
    b = len(x)
    n = len(idx)
    views = pair(x, wide)
    cur, z, p, zv, g = m.views(views.flatten(0, 1))
    z = z.reshape(b, 3, -1)
    current = cur.reshape(b, 3, 6)[:, 2]
    p = p.reshape(b, 3, 2, 6)[:, 2]
    g = g.reshape(b, 3, 2, 2)[:, 2]
    with torch.no_grad():
        pa = torch.tensor(
            [0.3, 0.02, 0.03, 4.5, 0.0, 0.0, 0.0, 0.90, 0.90, 0.90, 0.0, 0.0, 0.91],
            device="cuda",
        ).expand(b, -1)
        ref = render(x[:, 2], pa)
        refp, refz, _, _ = teacher.encoder(ref)
    scale = torch.tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0], device="cuda")
    delta = ((p - refp[:, None]) * scale).detach()
    severity = torch.stack(
        (delta[:, :, :4].norm(dim=2), delta[:, :, 4:].norm(dim=2)), 2
    )
    reliability = -2 * (0.13 + severity).log()
    loss_gate = F.smooth_l1_loss(g, reliability, beta=0.4)
    fusion = F.smooth_l1_loss(
        (current - refp) * scale, torch.zeros_like(current), beta=0.1
    )
    conf = (0.25 / (0.1 + severity)).clamp(max=1)
    weight = torch.cat(
        [conf[:, :, :1].expand(-1, -1, 4), conf[:, :, 1:].expand(-1, -1, 2)], 2
    )
    individual = (
        weight
        * F.smooth_l1_loss(
            p * scale, (refp * scale)[:, None].expand_as(p), reduction="none", beta=0.10
        )
    ).mean()
    zpair = F.smooth_l1_loss(z[:, 2] * 35, refz * 35, beta=0.2)
    lpred = []
    for part, source, ids in ((z[:n], src, idx), (z[n:], old, idx_old)):
        gt = source["f"][ids]
        yy = gt[:, :, 1:] - gt[:, :, :1]
        pred = forward(m, part, source["cmd"][ids])
        lpred.append(
            err(pred, yy)
            + 0.8
            * err(pred - pred.mean(1, keepdim=True), yy - yy.mean(1, keepdim=True))
        )
    prediction = lpred[0] + 0.35 * lpred[1]
    # Distill the unchanged native RGB stream without OpenCV or position labels.
    im = static[torch.randint(len(static), (48,), device="cuda")]
    clean = m.encoder(im)[0]
    with torch.no_grad():
        reference = teacher.encoder(im)[0]
    replay = F.smooth_l1_loss(clean * scale, reference * scale, beta=0.08)
    if check:
        grads = torch.autograd.grad(
            prediction,
            [
                m.encoder.view.cnn[1].weight,
                m.encoder.segment.net[0].weight,
                m.gate[0].weight,
                m.dynamics[0].weight,
            ],
            retain_graph=True,
        )
        assert all(t.isfinite().all() and t.norm() > 0 for t in grads)
        print("temporal gradients", [t.norm().item() for t in grads], flush=True)
    terms = torch.stack([fusion, individual, zpair, loss_gate, prediction, replay])
    return (
        fusion
        + 0.45 * individual
        + 0.14 * zpair
        + 0.14 * loss_gate
        + 0.35 * prediction
        + 0.65 * replay,
        terms.detach(),
    )


def train(base, cache, branches, clips, frames, out, epochs, wide=False):
    torch.manual_seed(86635)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    out.mkdir(exist_ok=True, parents=True)
    init = torch.load(base, map_location="cpu", weights_only=True)
    data = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    assert (
        data["branches"] == sha(branches)
        and data["clips"] == sha(clips)
        and data["source"] == init["config"]["base"]
    )

    def records(key, x):
        td = data[key]
        assert len(x) == len(td["rgb"])
        return dict(
            x=torch.from_numpy(x).cuda(),
            cmd=td["actions"].cuda(),
            f=td["target"].cuda(),
        )

    with np.load(branches) as f:
        src = records("train", f["world"][~f["val"], 0, :3])
    with np.load(clips) as f:
        old = records("old", f["world"][f["seeds"] % 10 != 0, :3])
    sample = []
    for path in sorted(frames.glob("*.npz"))[::4]:
        with np.load(path) as f:
            sample.append(f["rgb"][~f["val"], 0])
    static = torch.from_numpy(np.concatenate(sample)).cuda()
    teacher = Video().cuda().to(memory_format=torch.channels_last).eval()
    teacher.load_state_dict(init["model"])
    teacher.requires_grad_(False)
    m = Stereo().cuda().to(memory_format=torch.channels_last)
    state = m.state_dict()
    state.update(init["model"])
    m.load_state_dict(state)
    m.decoder.requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=a.parameters())
            for a in (
                m.encoder.view,
                m.encoder.segment,
                m.encoder.readout,
                m.gate,
                m.dynamics,
            )
        ],
        fused=True,
        weight_decay=0.001,
    )
    n = len(src["x"])
    steps = n // 48
    cfg = dict(base=sha(base), cache=sha(cache), seed=86635, epochs=epochs, bs=96)
    if wide:
        cfg["wide"] = True
    history = []
    path = out / "last.pt"
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        history = ck["history"]
    for e in range(len(history), epochs):
        t = time.monotonic()
        total = torch.zeros(6, device="cuda")
        for j, idx in enumerate(torch.randperm(n, device="cuda").split(48)):
            k = e * steps + j
            rate = min(1, (k + 10) / 80) * (
                0.08 + 0.92 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2
            )
            for group, r in zip(
                opt.param_groups, [0.000055, 0.00028, 0.00035, 0.004, 0.00024]
            ):
                group["lr"] = r * rate
            opt.zero_grad(set_to_none=True)
            loss, terms = training_step(
                m,
                teacher,
                src,
                idx,
                old,
                torch.randint(len(old["x"]), (48,), device="cuda"),
                static,
                k == 0,
                wide,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            total += terms
            if j % 160 == 0:
                print(
                    "training",
                    e + 1,
                    j + 1,
                    round(time.monotonic() - t, 2),
                    terms.tolist(),
                    flush=True,
                )
        torch.cuda.synchronize()
        sec = time.monotonic() - t
        history.append(
            dict(
                epoch=e + 1,
                steps=(e + 1) * steps,
                train=(total / steps).tolist(),
                ms=sec / steps * 1000,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
        save(
            path,
            dict(
                config=cfg,
                history=history,
                model=m.state_dict(),
                opt=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
        )
        read = torch.load(path, map_location="cpu", weights_only=True)
        assert all(
            torch.equal(read["model"][k], v.cpu()) for k, v in m.state_dict().items()
        )
        atomic_json(out / "epochs.json", history)
        print("epoch", e + 1, history[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "cache", "branches", "clips", "frames", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--wide", action="store_true")
    train(**vars(p.parse_args()))
