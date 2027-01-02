"""Counterfactual JEPA. No state, contact index, teacher pose, reward or goal in this optimizer."""

import argparse
import math
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from video_fit import Video
from train_view import save
from bank import sha, atomic_json


def fetch(ds, idx, view):
    z = ds["rgb"][idx, view]
    f = ds["target"][idx]
    return z, ds["actions"][idx], f[:, :, 1:] - f[:, :, :1]


def forward(m, z, a):
    b, f = a.shape[:2]
    context = z[:, None].expand(-1, f, -1, -1).flatten(0, 1)
    y = m.predict(context, a.flatten(0, 1)) - context[:, 2:3]
    return y.view(b, f, 3, -1)


def err(x, y):
    return F.smooth_l1_loss(60 * x, 60 * y, beta=0.12)


@torch.no_grad()
def metrics(m, val):
    scores = []
    for idx in torch.arange(len(val["rgb"]), device="cuda").split(128):
        z, a, y = fetch(val, idx, idx % 4)
        pred = forward(m, z, a)
        shuf = pred.roll(1, 1)
        scores.append(
            torch.stack(
                [
                    (pred - y).square().mean((1, 3)),
                    (shuf - y).square().mean((1, 3)),
                    y.square().mean((1, 3)),
                ],
                1,
            )
        )
    out = torch.cat(scores).mean(0).tolist()
    return dict(zip(("actual", "permuted", "stationary"), out))


def fit(base, cache, out, epochs, control, regroup=False):
    torch.set_num_threads(1)
    torch.manual_seed(85371)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    data = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
    assert data["source"] == sha(base)
    cfg = dict(
        seed=85371, base=sha(base), dataset=sha(cache), epochs=epochs, control=control
    )
    tr, old, test = [
        {k: v.cuda() for k, v in data[d].items()} for d in ("train", "old", "test")
    ]
    m = Video().cuda()
    m.load_state_dict(torch.load(base, weights_only=True, map_location="cpu")["model"])
    m.requires_grad_(False)
    m.dynamics.requires_grad_(True)
    opt = torch.optim.AdamW(
        m.dynamics.parameters(), lr=0.001, weight_decay=0.001, fused=True
    )
    path = out / "last.pt"
    if regroup:
        assert not control
        cfg["regroup"] = True
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
        history = ck["history"]
    n = len(tr["rgb"])
    bs = 256
    steps = n // bs
    assert n == bs * steps
    nf = len(old["rgb"])
    print("start", cfg["control"], n, steps, metrics(m, test), flush=True)
    for ep in range(len(history), epochs):
        t0 = time.monotonic()
        tot = torch.zeros(3, device="cuda")
        for j, idx in enumerate(torch.randperm(n, device="cuda").split(bs)):
            k = ep * steps + j
            lr = (
                0.00145
                * min(1, (k + 1) / 250)
                * (0.035 + 0.965 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2)
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            va = torch.randint(4, (bs,), device="cuda")
            rows = torch.randint(nf, (bs * 7,), device="cuda")
            vb = torch.randint(2, (bs * 7,), device="cuda")
            z, a, y = fetch(tr, idx, va)
            oldz, olda, oldy = fetch(old, rows, vb)
            if control:
                z, a, y = (
                    oldz[: bs * 5].reshape(bs, 5, 3, -1),
                    olda[: bs * 5].reshape(bs, 5, 6, 2),
                    oldy[: bs * 5].reshape(bs, 5, 3, -1),
                )
                zz = z.flatten(0, 1)
            else:
                zz = z[:, None].expand(-1, 5, -1, -1).flatten(0, 1)
            inp = torch.cat((zz, oldz[-2 * bs :]))
            cmd = torch.cat((a.flatten(0, 1), olda[-2 * bs :, 0]))
            pred = m.predict(inp, cmd) - inp[:, 2:3]
            main = pred[: bs * 5].view(bs, 5, 3, -1)
            match = err(main, y)
            if regroup:
                # Same examples, sequence of operations and random draws. Change only
                # which histories share the five-element mean in the contrastive term.
                # Each column shifts by a different offset, preserving every (pred,y) pair.
                cols = torch.arange(5, device="cuda")[None]
                rows_for_mean = (
                    torch.arange(bs, device="cuda")[:, None] + cols * 47
                ) % bs
                main, y = main[rows_for_mean, cols], y[rows_for_mean, cols]
            contrast = err(
                main - main.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
            )
            replay = err(pred[bs * 5 :], oldy[-2 * bs :, 0])
            L = match + 0.85 * contrast + 0.35 * replay
            if k == 0:
                trial = cmd.clone()
                trial[:, 3:] += 98
                assert torch.equal(
                    pred[:, 0], (m.predict(inp, trial) - inp[:, 2:3])[:, 0]
                )
            L.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                m.dynamics.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            tot += torch.stack((L.detach(), contrast.detach(), grad))
        torch.cuda.synchronize()
        sec = time.monotonic() - t0
        val = metrics(m, test)
        row = dict(
            epoch=ep + 1,
            steps=(ep + 1) * steps,
            seconds=sec,
            ms=1e3 * sec / steps,
            train=(tot / steps).tolist(),
            val=val,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        history.append(row)
        save(
            path,
            dict(
                config=cfg,
                model=m.state_dict(),
                opt=opt.state_dict(),
                history=history,
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
        )
        atomic_json(out / "epochs.json", history)
        if ep % 10 == 0 or ep == epochs - 1:
            print(
                ep + 1,
                round(row["train"][0], 6),
                round(row["ms"], 2),
                val["actual"][-1],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    read = torch.load(path, map_location="cpu", weights_only=True)
    assert all(
        torch.equal(read["model"][k], v.cpu()) for k, v in m.state_dict().items()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "cache", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--control", action="store_true")
    p.add_argument("--regroup", action="store_true")
    fit(**vars(p.parse_args()))
