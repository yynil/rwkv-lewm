"""Frozen stateful PushT features, new supervised Meta-World readout. No expert in the policy."""

import json
import math
import os
import time

import numpy as np
import torch
from torch import nn
from world import ROOT, TASKS, TRAIN, write

OUT = ROOT / "results"
CK = ROOT / "checkpoints"
N = 48


def vector(s, task):
    # Privileged state probe. Only current geometry, no future observations or labels.
    hand, obj, aux, goal = s[:, :3], s[:, 4:7], s[:, 11:14], s[:, -3:]
    if task == "reach-v3":
        d = goal - hand
        return torch.cat([d * 6, d.tanh() * 4, torch.ones_like(s[:, :1])], 1)
    rel = hand - obj
    parts = [
        rel * 8,
        (rel * 36).tanh(),
        (goal - obj) * 5,
        (goal - hand) * 4,
        s[:, 3:4],
        obj[:, 2:3] * 10,
        rel[:, :2].norm(dim=1, keepdim=True) * 20,
        rel.norm(dim=1, keepdim=True) * 9,
        torch.ones_like(s[:, :1]),
    ]
    if task == "stick-push-v3":
        parts.extend([(aux - obj) * 6, (goal - aux) * 5, (aux - hand) * 5])
    return torch.cat(parts, 1).clamp(-3, 3)


def mat(n, g):
    return torch.linalg.qr(torch.randn(192, n, generator=g)).Q.T.contiguous() * (192 / n) ** 0.5


class Features:
    def __init__(self, task):
        self.task = task
        self.net = torch.jit.load(str(CK / "core.ts"), map_location="cpu").eval()
        gen = torch.Generator().manual_seed(3072)
        self.W = mat(vector(torch.zeros(1, 39), task).shape[1], gen)
        self.U = mat(4, gen)
        self.reset()

    def reset(self):
        self.mem = None
        self.age = 0

    @torch.no_grad()
    def __call__(self, state, previous, clear=False):
        if clear:
            self.reset()
        x = vector(torch.as_tensor(state, dtype=torch.float32), self.task) @ self.W
        u = torch.as_tensor(previous, dtype=torch.float32) @ self.U * 0.25
        if not self.age:
            y, self.mem = self.net.first(x, u)
        elif self.age == 1:
            y, self.mem = self.net.second(x, u, self.mem)
        else:
            y, self.mem = self.net.later(x, u, self.mem)
        self.age += 1
        assert torch.isfinite(y).all()
        return y


def features(core, data):
    lengths = data["lengths"]
    out = torch.empty(sum(lengths), 192)
    start = np.cumsum(lengths) - lengths
    core.reset()
    for t in range(max(lengths)):
        active = lengths > t
        idx = start + np.minimum(lengths - 1, t)
        y = core(data["obs"][idx], data["prev"][idx])
        out[idx[active]] = y[active]
    return out


def model():
    return nn.Sequential(
        nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 4)
    )


def save(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def train(task):
    torch.manual_seed(3072)
    core = Features(task)
    data = np.load(OUT / f"{task}-demo.npz")
    assert np.array_equal(data["seeds"], TRAIN)
    start = time.monotonic()
    x = features(core, data)
    y = torch.from_numpy(data["label"]).float()
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.1)
    x = (x - mu) / sd
    head = model()
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    path = CK / task
    path.mkdir(exist_ok=True)
    history = []
    for ep in range(N + 1):
        if ep:
            opt.param_groups[0]["lr"] = 0.00015 + 0.00185 * 0.5 * (
                1 + math.cos(math.pi * (ep - 1) / N)
            )
            for i in torch.randperm(len(x)).split(256):
                loss = (head(x[i]) - y[i]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            loss = float((head(x) - y).square().mean())
        history.append(dict(epoch=ep, mse=loss, steps=ep * math.ceil(len(x) / 256)))
        if ep in (0, 1, 4, 12, 24, N):
            print(task, ep, loss, round(time.monotonic() - start, 2))
            save(
                path / f"epoch-{ep:02}.pt",
                dict(
                    head=head.state_dict(),
                    optimizer=opt.state_dict(),
                    mu=mu,
                    sd=sd,
                    task=task,
                    epoch=ep,
                    source=json.loads((CK / "source.json").read_text()),
                    rng=torch.get_rng_state(),
                ),
            )
            write(OUT / f"{task}-loss.json", history)
    return core


def load(task, ep):
    weights = torch.load(CK / task / f"epoch-{ep:02}.pt", map_location="cpu", weights_only=True)
    assert (
        weights["task"] == task
        and weights["epoch"] == ep
        and weights["source"] == json.loads((CK / "source.json").read_text())
    )
    head = model()
    head.load_state_dict(weights["head"])
    head.eval()
    return lambda x: head((x - weights["mu"]) / weights["sd"]).clamp(-1, 1)


if __name__ == "__main__":
    import sys

    for task in sys.argv[1:] or TASKS:
        train(task)
