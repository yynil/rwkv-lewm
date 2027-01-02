"""Train only the RGB student. The downstream contact dynamics stay frozen."""

import argparse
import json
import time
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from bank import atomic_json, sha
from augment import generate, draw
from train_view import save
from student import TrainModel, pose_norm, pose_xy


def load(folder):
    meta = json.loads((folder / "complete.json").read_text())
    ds = {}
    for name in ("train", "val"):
        n = meta[name]
        ds[name] = [
            torch.empty((n, 2, 96, 96, 3), device="cuda", dtype=torch.uint8),
            torch.empty((n, 2, 6), device="cuda"),
            torch.empty((n, 4, 2), device="cuda"),
        ]
    count = {"train": 0, "val": 0}
    for i in range(meta["shards"]):
        with np.load(folder / f"{i:03}.npz") as d:
            val = d["val"]
            for j, k in enumerate(("rgb", "pose", "command")):
                v = d[k]
                for name, sub in (("train", ~val), ("val", val)):
                    start = count[name]
                    end = start + int(sub.sum())
                    ds[name][j][start:end].copy_(torch.from_numpy(v[sub]))
                    if j == 2:
                        count[name] = end
    for k in count:
        assert count[k] == meta[k]
    return ds["train"], ds["val"]


def labels(rgb):
    # Match the offline OpenCV teacher on the unwarped training images only.
    r, g, b = rgb.float().unbind(-1)
    block = (b - r >= 16) & (b - r <= 57) & (b - g >= 1) & (b - g <= 31)
    puck = b - r >= 61
    return torch.stack((block, puck), 1).float()


def clutter(rgb):
    # Other examples' silhouettes, independently shifted, on the background.
    # Never use the simulator's target, success or desired pose.
    r = torch.rand(len(rgb), 6, device=rgb.device)
    yy = torch.arange(96, device=rgb.device)
    offsets = (r[:, :2] * 45).long() - 22
    batch = torch.randperm(len(rgb), device=rgb.device)
    source = labels(rgb)[:, 0]
    mask = source[
        batch[:, None, None],
        (yy[None, :, None] + offsets[:, 0, None, None]) % 96,
        (yy[None, None, :] + offsets[:, 1, None, None]) % 96,
    ]
    tint = r[:, 2:5] * 50 + 116
    tint[:, 1] += 89
    color = (tint[:, None, None, :] - 255) * (r[:, 5, None, None, None] < 0.65)
    bg = ((rgb[..., 0].float() - 150) / 105).clamp(0, 1)
    return (rgb.float() + color * (mask * bg)[..., None]).round().clamp(0, 255).byte()


def bootstrap(model, x, adapt):
    from viewnet import normrgb

    opt = torch.optim.AdamW(model.segment.parameters(), lr=0.01, fused=True)
    for i in range(650):
        rgb = x[torch.randint(len(x), (72,), device="cuda"), 0]
        masks = labels(rgb)
        img = normrgb(clutter(rgb) if adapt else rgb)
        logits = model.segment(img + torch.randn_like(img) * 0.002)
        loss = F.binary_cross_entropy_with_logits(
            logits,
            masks,
            pos_weight=torch.tensor([12, 36], device="cuda").view(1, 2, 1, 1),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 250 == 0:
            print("distill maps", i, loss.item(), logits.amax().item(), flush=True)


def metric(pred, y):
    x = pose_xy(pred)
    xy = (x[:, :2] - y[:, :2]).norm(dim=-1)
    angle = (
        (x[:, 2:4] - y[:, 2:4]).norm(dim=-1).mul(0.5).clamp(max=1).asin() * 360 / np.pi
    )
    puck = (x[:, 4:] - y[:, 4:]).norm(dim=-1)
    z = torch.stack([xy, angle, puck], 1)
    return dict(mean=z.mean(0).tolist(), p95=z.quantile(0.95, dim=0).tolist())


@torch.no_grad()
def evaluate(m, ds, full=False):
    m.eval()
    x, y, cmd = ds
    n = len(x) if full else 1536
    out = {}
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(99227)
        for mode in (
            ["base", "lighting", "shift", "rotation", "tilt", "mixed"]
            if full
            else ["base", "mixed"]
        ):
            z = []
            xy = []
            coef = []
            for a in x[:n].split(192):
                rgb, t = generate(
                    a[:, 0],
                    draw(len(a), "cuda"),
                    m.encoder.coord,
                    mode,
                    wide=m.encoder.view.wide,
                )
                p, h, v, _ = m.encoder(rgb)
                xy.append(p)
                z.append(h)
                coef.append(v - t)
            out[mode] = metric(torch.cat(xy), y[:n, 0])
            out[mode]["coeff"] = torch.cat(coef).abs().mean(0).tolist()
            if mode == "mixed":
                now = torch.cat(z)
                fu = torch.cat([m.encoder(a[:, 1])[1] for a in x[:n].split(192)])
                for name, act in [
                    ("correct", cmd[:n]),
                    ("shuffle", cmd[:n].roll(139, 0)),
                ]:
                    p = m.predict(torch.cat((now, act.flatten(1) / 256 - 1), 1))
                    out[name] = float(F.mse_loss(p, fu))
                out["persistence"] = float(F.mse_loss(now, fu))
                out["latent_std"] = float(now.std(dim=0).mean())
    return out


def loss(m, ds, idx, check=False, adapt=False):
    x, y, a = [s[idx] for s in ds]
    b = len(x)
    ref = torch.cat([x[:, 0], x[:, 0], x[:, 1]])
    rgb, t = generate(
        clutter(ref) if adapt else ref,
        draw(3 * b, "cuda"),
        m.encoder.coord,
        wide=m.encoder.view.wide,
    )
    target = pose_norm(torch.cat([y[:, 0], y[:, 0], y[:, 1]]))
    pose, z, view, maps, pred, dec, fd = m(rgb, a)
    scale = torch.tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0], device="cuda")
    za, zb, zf = z.chunk(3)
    phy = F.smooth_l1_loss(pose * scale, target * scale, beta=0.08)
    vloss = F.smooth_l1_loss(view, t, beta=0.04)
    pair = F.smooth_l1_loss(
        pose[:b] * scale, pose[b : b * 2] * scale, beta=0.1
    ) + 0.1 * F.mse_loss(za, zb)
    mask = labels(ref[:b])
    maps_loss = (
        (maps[:b] - mask).square().mean((0, 2, 3))
        * torch.tensor([8.0, 40.0], device="cuda")
    ).sum()
    jepa = F.mse_loss(pred, zf)
    recon = F.smooth_l1_loss(dec, target, beta=0.06)
    future = F.smooth_l1_loss(fd, target[b * 2 :], beta=0.08)
    total = (
        phy
        + 0.24 * pair
        + 1.2 * vloss
        + 0.16 * maps_loss
        + 0.25 * jepa
        + 0.3 * recon
        + 0.08 * future
    )
    if check:
        g = torch.autograd.grad(
            jepa,
            [z, m.encoder.segment.net[0].weight, m.encoder.view.cnn[1].weight],
            retain_graph=True,
        )
        assert all(t.isfinite().all() and t.norm() > 0 for t in (*g, g[0][b * 2 :]))
        print("JEPA gradients", [v.norm().item() for v in g], flush=True)
    return total, torch.stack(
        (phy, pair, vloss, maps_loss, jepa, recon, future)
    ).detach()


def run(folder, root, epochs, bs, adapt, wide):
    torch.set_num_threads(1)
    seed = 44219 if wide else (44218 if adapt else 44217)
    torch.manual_seed(seed)
    root.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    start = time.monotonic()
    train, val = load(folder)
    m = TrainModel(wide).cuda().to(memory_format=torch.channels_last)
    view = (adapt.parent if adapt and not wide else root) / "view.pt"
    init = torch.load(adapt or view, weights_only=True, map_location="cpu")
    if wide:
        assert adapt
        fresh = torch.load(view, weights_only=True, map_location="cpu")
        assert fresh["epoch"] == 16
        merged = {
            k: v for k, v in init["model"].items() if not k.startswith("encoder.view.")
        }
        merged.update({"encoder.view." + k: v for k, v in fresh["model"].items()})
        m.load_state_dict(merged, strict=True)
    else:
        (m if adapt else m.encoder.view).load_state_dict(init["model"])
    config = dict(
        dataset=sha(folder / "complete.json"),
        view=sha(view),
        epochs=epochs,
        batch=bs,
        seed=seed,
    )
    rates = [0.00012, 0.0018, 0.0026]
    if adapt:
        config.update(adapt=sha(adapt))
        rates = [0.00008, 0.0018, 0.0012]
    if wide:
        config["wide"] = True
        rates = [0.00015, 0.00075, 0.0012]
    path = root / "last.pt"
    assert path != adapt
    count = len(train[0])
    steps = math.ceil(count / bs)
    print(
        "ready",
        count,
        "batch",
        bs,
        "parameters",
        sum(p.numel() for p in m.encoder.parameters()),
        "elapsed",
        time.monotonic() - start,
        flush=True,
    )
    if not path.exists() and not wide:
        bootstrap(m.encoder, train[0], adapt)
    params = [list(net.parameters()) for net in (m.encoder.view, m.encoder.segment)]
    others = [
        p
        for name, p in m.named_parameters()
        if not name.startswith(("encoder.view", "encoder.segment"))
    ]
    opt = torch.optim.AdamW(
        [dict(params=p) for p in params + [others]], fused=True, weight_decay=0.001
    )
    history = []
    if path.exists():
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert ck["config"] == config
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
    for e in range(len(history), epochs):
        m.train()
        begin = time.monotonic()
        tot = torch.zeros(7, device="cuda")
        for j, idx in enumerate(torch.randperm(count, device="cuda").split(bs)):
            k = e * steps + j
            rate = min(1, (k + 5) / 100) * (
                0.075 + 0.925 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2
            )
            for g, r in zip(opt.param_groups, rates):
                g["lr"] = r * rate
            opt.zero_grad(set_to_none=True)
            L, v = loss(m, train, idx, k == 0, adapt)
            L.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            tot += v * len(idx)
            if j % 150 == 0:
                print(
                    "train",
                    e + 1,
                    j + 1,
                    "of",
                    steps,
                    "loss",
                    round(L.item(), 5),
                    "motion",
                    round(v[0].item(), 5),
                    "jepa",
                    round(v[4].item(), 5),
                    "s",
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        secs = time.monotonic() - begin
        result = evaluate(m, val, e == epochs - 1)
        history.append(
            dict(
                epoch=e + 1,
                steps=(e + 1) * steps,
                seconds=secs,
                ms=secs / steps * 1000,
                training=(tot / count).tolist(),
                val=result,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
        save(
            path,
            dict(
                config=config,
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
        save(root / "encoder.pt", m.encoder.state_dict())
        atomic_json(root / "epochs.json", history)
        print(
            "epoch",
            e + 1,
            "base",
            result["base"]["mean"],
            "mixed",
            result["mixed"]["mean"],
            "JEPA",
            result["correct"],
            result["shuffle"],
            result["persistence"],
            "s",
            secs,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--adapt", type=Path)
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    run(args.folder, args.root, args.epochs, args.batch, args.adapt, args.wide)
