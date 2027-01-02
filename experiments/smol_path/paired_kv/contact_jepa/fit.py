"""Adapt the Hybrid transition and parallel JEPA prefix head to goal-free local contact motion."""

import argparse
import math
import os
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from bank import PAST, FUTURE, LENGTH, atomic_json, sha
from sequence import EpisodeDynamics
from prefix_jepa import PrefixHead


def mlp(n, m):
    return nn.Sequential(nn.Linear(n, 192), nn.GELU(), nn.Linear(192, m))


class ContactWorld(nn.Module):
    def __init__(self, parent=None):
        super().__init__()
        self.dynamics = EpisodeDynamics("Hybrid", True)
        self.prefix = PrefixHead()
        if parent:
            w = torch.load(parent, weights_only=True, map_location="cpu", mmap=True)
            for name in ("dynamics", "prefix"):
                subset = {
                    k[len(name) + 1 :]: v
                    for k, v in w.items()
                    if k.startswith(name + ".")
                }
                if name == "prefix":
                    subset["pos"] = subset["pos"][:, :64]
                getattr(self, name).load_state_dict(subset, strict=True)
        self.state = mlp(11, 192)
        self.act = mlp(2, 192)
        self.pose = mlp(3, 192)
        self.decode = mlp(192, 3)
        self.register_buffer(
            "scale", torch.tensor([6.0, 12.0, 18.0, 24.0])[None, :, None]
        )

    def forward(self, x, a):
        assert x.shape[1:] == (PAST + 1, 11) and a.shape[1:] == (PAST + FUTURE, 2)
        z = self.state(x)
        controls = self.act(a)
        h, _ = self.dynamics(
            z[:, :PAST].contiguous(), cond=controls[:, :PAST].contiguous()
        )
        pred = self.prefix(z[:, PAST], h[:, -1], controls[:, PAST:])
        return self.decode(pred).float() * self.scale, pred.float()

    def loss(self, x, a, y):
        out, z = self(x, a)
        target = self.pose(y / self.scale)
        # Both latent branches receive gradients. Reconstruction anchors the latent to motion.
        p = F.smooth_l1_loss(out / self.scale, y / self.scale, beta=0.06)
        j = F.mse_loss(z, target)
        r = F.smooth_l1_loss(self.decode(target), y / self.scale, beta=0.06)
        return p + 0.25 * j + 0.25 * r, torch.stack(
            [p.detach(), j.detach(), r.detach()]
        )


def data(root, key):
    with np.load(root / (key + ".npz")) as z:
        return [torch.from_numpy(z[k]).cuda() for k in ["x", "a", "y"]]


@torch.no_grad()
def assess(m, ds):
    m.eval()
    x, a, y = ds
    a2 = a.clone()
    a2[:, PAST:] = a[:, PAST:].roll(113, 0)

    def predict(c):
        return torch.cat([m(i, j)[0] for i, j in zip(x.split(512), c.split(512))])

    def scores(v):
        d = v - y
        pos = d[:, :, :2].norm(dim=-1)
        yaw = d[:, :, 2].abs() * 180 / (np.pi * LENGTH)
        active = y[:, :, 2].abs() > (np.pi / 180 * LENGTH)
        sign = ((v[:, :, 2] * y[:, :, 2] > 0) & active).sum(0) / active.sum(0)
        return dict(
            mean_xy=pos.mean(0).tolist(),
            mean_deg=yaw.mean(0).tolist(),
            mse=d.square().mean((0, 2)).tolist(),
            yaw_sign=sign.tolist(),
        )

    pred = predict(a)
    # Compare identical batch shapes so BF16 GEMM tiling cannot confound causality.
    sub = a[:512].clone()
    sub[:, -1] += 2
    changed = m(x[:512], sub)[0]
    torch.testing.assert_close(pred[:512, :-1], changed[:, :-1], atol=0, rtol=0)
    assert (pred[:512, -1] - changed[:, -1]).abs().mean() > 1e-4
    batch_delta = (pred[:128] - m(x[:128], a[:128])[0]).abs().max().item()
    return dict(
        batch_max=batch_delta,
        correct=scores(pred),
        shuffle=scores(predict(a2)),
        persistence=scores(torch.zeros_like(y)),
        turning_examples=(y[:, :, 2].abs() > (np.pi / 180 * LENGTH)).sum(0).tolist(),
    )


def save(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)


def run(root, parent, epochs=3, bs=512):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    torch.manual_seed(5316)
    cfg = dict(
        seed=5316,
        epochs=epochs,
        batch=bs,
        parent=sha(parent) if parent is not None else None,
        bank=sha(root / "data.json"),
        train=sha(root / "train.npz"),
        val=sha(root / "val.npz"),
    )
    m = ContactWorld(parent).cuda()
    tr = data(root, "train")
    va = data(root, "val")
    n = len(tr[0])
    opt = torch.optim.AdamW(
        [
            dict(params=m.dynamics.parameters()),
            dict(
                params=[
                    p for k, p in m.named_parameters() if not k.startswith("dynamics.")
                ]
            ),
        ],
        weight_decay=0.01,
        fused=True,
    )
    path = root / "last.pt"
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["cfg"] == cfg
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["history"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        del ck
    batches = math.ceil(n / bs)
    print(
        "device",
        torch.cuda.get_device_name(),
        "parameters",
        sum(p.numel() for p in m.parameters()),
        cfg,
        batches,
        flush=True,
    )
    for e in range(len(history), epochs):
        m.train()
        tot = torch.zeros(5, device="cuda")
        torch.cuda.synchronize()
        t0 = time.monotonic()
        for j, idx in enumerate(torch.randperm(n, device="cuda").split(bs)):
            i = e * batches + j
            lr = (
                4e-4
                * min(1, (i + 1) / 100)
                * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / (batches * epochs))))
            )
            opt.param_groups[0]["lr"] = 0.12 * lr
            opt.param_groups[1]["lr"] = lr
            x, a, y = (d[idx] for d in tr)
            opt.zero_grad(set_to_none=True)
            loss, values = m.loss(x, a, y)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(
                m.parameters(), 1.0, error_if_nonfinite=True
            )
            if not i:
                for mod in (m.dynamics, m.prefix, m.state, m.act, m.pose, m.decode):
                    assert (
                        sum(
                            p.grad.square().sum()
                            for p in mod.parameters()
                            if p.grad is not None
                        )
                        > 0
                    )
            opt.step()
            tot += torch.cat([values, g[None], (g > 1).float()[None]]) * len(idx)
            if j % 200 == 0:
                print(
                    e + 1,
                    j + 1,
                    "of",
                    batches,
                    "loss",
                    round(loss.item(), 6),
                    "s",
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t0
        report = assess(m, va)
        rec = dict(
            epoch=e + 1,
            step=(e + 1) * batches,
            train_s=elapsed,
            ms=elapsed * 1000 / batches,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            train=dict(
                zip(
                    ("motion", "latent", "reconstruction", "gradient", "clip_fraction"),
                    (tot / n).tolist(),
                )
            ),
            val=report,
        )
        history.append(rec)
        save(
            path,
            dict(
                cfg=cfg,
                history=history,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
        )
        test = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert test["history"] == history and all(
            torch.equal(v.cpu(), test["model"][k]) for k, v in m.state_dict().items()
        )
        del test
        atomic_json(root / "epochs.json", history)
        print("saved", rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("parent", type=Path, nargs="?")
    init.add_argument(
        "--scratch",
        action="store_true",
        help="Use standard fresh Hybrid and prefix initialization, without pretrained weights.",
    )
    args = p.parse_args()
    run(args.root, args.parent)
