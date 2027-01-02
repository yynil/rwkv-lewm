"""Paired training. Only view, colour segmenter and pose readout may update."""

from pathlib import Path
import argparse
import json
import math
import os
import time
import shutil
import torch
from torch.nn import functional as F
from bank import sha, atomic_json
from focus_data import build
from jeplan import load_net
from train_view import save
from train_dynamics import err, forward


def objective(net, pair, first):
    def cat(k):
        return torch.cat([v[k] for v in pair])

    x = cat("rgb")
    b, t = x.shape[:2]
    p, z, cam, _ = net.encoder(x.flatten(0, 1))
    scale = p.new_tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0])
    pose = F.smooth_l1_loss(p * scale, cat("pose").reshape_as(p) * scale, beta=0.12)
    hidden = F.smooth_l1_loss(z * 25, cat("z").reshape_as(z) * 25, beta=0.12)
    view = F.smooth_l1_loss(cam, cat("cam").reshape_as(cam), beta=0.12)

    def pred(sample, y):
        guess = forward(net, y, sample["cmd"])
        ref = sample["future"] - sample["z"][:, None, 2:3]
        return err(guess, ref) + 0.8 * err(
            guess - guess.mean(1, keepdim=True), ref - ref.mean(1, keepdim=True)
        )

    a, c = z.view(b, t, -1).chunk(2)
    future = pred(pair[0], a) + 0.35 * pred(pair[1], c)
    if first:
        g = torch.autograd.grad(
            future,
            [
                net.encoder.view.cnn[1].weight,
                net.encoder.segment.net[0].weight,
                net.encoder.readout[0].weight,
            ],
            retain_graph=True,
        )
        assert all(v.isfinite().all() and v.norm() > 0 for v in g)
        print("future gradients", [float(v.norm()) for v in g], flush=True)
    total = pose + 0.16 * hidden + 0.17 * view + 0.35 * future
    return total, torch.stack((total, pose, hidden, view, future)).detach()


def train(base, data, meta, out, arm):
    torch.manual_seed(741003)
    m = load_net(base / "last.pt")
    modules = [m.encoder.view, m.encoder.segment, m.encoder.readout]
    for p in modules:
        p.requires_grad_(True)
    m.train()
    frozen = {
        k: v.cpu().clone() for k, v in m.named_parameters() if not v.requires_grad
    }
    params = [v for v in m.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=p.parameters()) for p in modules], weight_decay=0.001, fused=True
    )
    bs = 48
    steps = math.ceil(max(len(x["id"]) for x in data) / bs)
    dest = out / arm
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "last.pt"
    epochs = 4
    cfg = dict(
        base=sha(base / "last.pt"),
        data=meta,
        code=sha(Path(__file__)),
        arm=arm,
        seed=741003,
        epochs=epochs,
        batch=bs * 2,
        updated=sum(p.numel() for p in params),
        frozen=sum(p.numel() for p in frozen.values()),
    )
    history = []
    if path.exists():
        old = torch.load(path, weights_only=True, map_location="cpu")
        assert old["config"] == cfg
        m.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        torch.set_rng_state(old["rng"])
        torch.cuda.set_rng_state(old["cuda"])
        history = old["history"]

    def draws(x):
        n = len(x["id"])
        return torch.cat(
            (
                torch.randperm(n, device="cuda"),
                torch.randint(n, (steps * bs - n,), device="cuda"),
            )
        ).split(bs)

    def select(x, j, use):
        v = {k: x[k][j] for k in ("pose", "cam", "cmd", "z", "future")}
        v["rgb"] = torch.where(
            use[:, None, None, None, None], x["blur"][j], x["sharp"][j]
        )
        return v

    torch.cuda.reset_peak_memory_stats()
    for ep in range(len(history), epochs):
        s = torch.zeros(5, device="cuda")
        torch.cuda.synchronize()
        t = time.monotonic()
        ix = [draws(x) for x in data]
        schedule = torch.stack([torch.cat(perm) for perm in ix])
        import hashlib

        order = hashlib.sha256(schedule.cpu().numpy()).hexdigest()
        for j, idx in enumerate(zip(*ix, strict=True)):
            k = ep * steps + j
            rate = min(1, (k + 8) / 75) * (
                0.08 + 0.92 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2
            )
            for g, lr in zip(
                opt.param_groups, [0.000077, 0.0009, 0.00034], strict=True
            ):
                g["lr"] = lr * rate
            opt.zero_grad(set_to_none=True)
            use = (((torch.arange(bs, device="cuda") + k) % 4) != 0) & (arm == "focus")
            pair = [select(x, i, use) for x, i in zip(data, idx, strict=True)]
            loss, v = objective(m, pair, k == 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
            opt.step()
            s += v
        torch.cuda.synchronize()
        history.append(
            dict(
                epoch=ep + 1,
                step=(ep + 1) * steps,
                loss=(s / steps).tolist(),
                ms=1000 * (time.monotonic() - t) / steps,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                order=order,
            )
        )
        save(
            path,
            dict(
                model=m.state_dict(),
                opt=opt.state_dict(),
                config=cfg,
                history=history,
                rng=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
        )
        check = torch.load(path, weights_only=True, map_location="cpu")
        assert all(
            torch.equal(v.cpu(), check["model"][k]) and v.isfinite().all()
            for k, v in m.state_dict().items()
        )
        assert all(torch.equal(check["model"][k], v) for k, v in frozen.items())
        assert all(
            int(v["step"]) == history[-1]["step"]
            for v in check["opt"]["state"].values()
        )
        atomic_json(dest / "epochs.json", history)
        print(arm, history[-1], flush=True)
    # Do not recompute a different contact-response prior from the updated
    # visual path. Bind the exact common table to each evaluation manifest.
    origin = json.loads((base / "query.json").read_text())
    assert origin["model"] == cfg["base"] and origin["effect"] == sha(
        base / "effect.npy"
    )
    shutil.copyfile(base / "effect.npy", dest / "effect.partial")
    os.replace(dest / "effect.partial", dest / "effect.npy")
    assert sha(dest / "effect.npy") == origin["effect"]
    atomic_json(
        dest / "query.json",
        dict(origin, model=sha(path), frozen_table_source=cfg["base"]),
    )
    print(arm, cfg["updated"], cfg["frozen"], flush=True)
    return history


def run(base, branches, clips, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = load_net(base / "last.pt")
    a, b, meta = build(ref, branches, clips)
    del ref
    out.mkdir(exist_ok=True, parents=True)
    atomic_json(out / "accepted.json", meta)
    h = [train(base, (a, b), meta, out, k) for k in ["sharp", "focus"]]
    assert [q["order"] for q in h[0]] == [q["order"] for q in h[1]]
    print("paired terminal steps", h[1][-1]["step"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "branches", "clips", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
