"""Train action-conditioned JEPA on synchronized clips. Camera B supplies future targets."""

import argparse
import math
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from bank import atomic_json, sha
from student import Encoder, mlp, pose_norm
from train_view import save
from studio import load, render, cameras, targets, draw


class Video(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(True, True)
        # A fixed projection keeps the regression targets in the V3 latent coordinates.
        self.encoder.project.requires_grad_(False)
        self.decoder = mlp(192, 192, 6)
        self.dynamics = nn.Sequential(
            nn.Linear(3 * 192 + 12 + 3, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 192),
        )
        self.register_buffer(
            "mask",
            torch.tensor(
                [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("horizon", torch.eye(3))

    def predict(self, z, actions):
        assert z.shape[1:] == (3, 192) and actions.shape[1:] == (6, 2)
        # Executed actions from t-2,t-1 and candidate prefixes of length 1,2,4.
        a = self.mask[None, :, :, None] * (actions[:, None] / 256 - 1)
        h = torch.cat((z[:, 2], 8 * (z[:, 2] - z[:, 1]), 8 * (z[:, 1] - z[:, 0])), 1)
        inp = torch.cat(
            (
                h[:, None, :].expand(-1, 3, -1),
                4 * a.flatten(2),
                self.horizon[None].expand(len(z), -1, -1),
            ),
            2,
        )
        return z[:, 2:3] + 0.1 * self.dynamics(inp)

    def encode(self, x):
        b = len(x)
        p, z, v, _ = self.encoder(x.flatten(0, 1))
        return tuple(t.reshape(b, -1, t.shape[-1]) for t in (p, z, v))


def batch(data, idx, kind="train", style=None):
    states, a, y = (t[idx] for t in data)
    b = len(a)
    pa = cameras(draw(b), torch.arange(-2, 1, device="cuda")[None].expand(b, -1), kind)
    pb = cameras(
        draw(b), torch.tensor([0, 1, 2, 4], device="cuda")[None].expand(b, -1), kind
    )
    params = torch.cat([pa, pb], 1)
    frames = render(states[:, [0, 1, 2, 2, 3, 4, 6]], params, style=style)
    return frames, a, pose_norm(y.flatten(0, 1)).reshape(b, 2, 6), targets(params)


def loss(m, x, a, y, t, check):
    p, z, v = m.encode(x)
    pred = m.predict(z[:, :3], a)
    target = z[:, 4:]
    scale = torch.tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0], device="cuda")
    pose = F.smooth_l1_loss(p[:, [2, 3, 6]] * scale, y[:, [0, 0, 1]] * scale, beta=0.10)
    pair = F.smooth_l1_loss(p[:, 2] * scale, p[:, 3] * scale, beta=0.15) + F.mse_loss(
        z[:, 2], z[:, 3]
    )
    view = F.smooth_l1_loss(v, t, beta=0.04)
    jepa = F.mse_loss(pred, target)
    recon = F.smooth_l1_loss(m.decoder(z[:, [2, 6]]), y, beta=0.05)
    future = F.smooth_l1_loss(m.decoder(pred[:, 2]), y[:, 1], beta=0.05)
    if check:
        g = torch.autograd.grad(
            jepa,
            [z, m.encoder.view.cnn[1].weight, m.encoder.segment.net[0].weight],
            retain_graph=True,
        )
        norms = [d.norm().item() for d in (g[0][:, :3], g[0][:, 4:], *g[1:])]
        assert all(0 < i < math.inf for i in norms)
        a2 = a.clone()
        a2[:, 3:] += 17
        assert torch.equal(pred[:, 0], m.predict(z[:, :3], a2)[:, 0])
        print("JEPA gradient norms, prefix isolation OK", norms)
    total = pose + 0.22 * pair + 1.1 * view + 20 * jepa + 1.5 * recon + 1.5 * future
    return total, torch.stack((pose, pair, view, jepa, recon, future)).detach()


@torch.no_grad()
def evaluate(m, val, n):
    m.eval()
    result = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(55124)
        for idx in torch.arange(n, device="cuda").split(96):
            x, a, y, t = batch(val, idx, "moving")
            p, z, _ = m.encode(x)
            b = a.clone()
            b[:, 2:] = val[1][(idx + 673) % n, 2:]
            pred = m.predict(z[:, :3], a)
            shuf = m.predict(z[:, :3], b)
            result.append(
                torch.cat(
                    [((s - z[:, 4:]) ** 2).mean(-1) for s in (pred, shuf, z[:, 2:3])]
                    + [(p[:, 2, :2] - y[:, 0, :2]).norm(dim=-1, keepdim=True) * 256],
                    1,
                )
            )
    v = torch.cat(result).mean(0).tolist()
    return dict(correct=v[:3], shuffled=v[3:6], persistence=v[6:9], center_error=v[-1])


def revisit(m, static, b):
    from augment import generate, draw as perturb
    from fit_rgb import clutter

    rgb, y, _ = static
    idx = torch.randint(len(y), (b,), device="cuda")
    clean = rgb[idx, 0]
    frames, t = generate(
        clutter(torch.cat([clean, clean])),
        perturb(2 * b, "cuda"),
        m.encoder.coord,
        wide=True,
    )
    p, z, v, _ = m.encoder(frames)
    label = pose_norm(y[idx, 0]).repeat(2, 1)
    scale = torch.tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0], device="cuda")
    pose = F.smooth_l1_loss(p * scale, label * scale, beta=0.10)
    pair = F.smooth_l1_loss(p[:b] * scale, p[b:] * scale, beta=0.15) + F.mse_loss(
        z[:b], z[b:]
    )
    view = F.smooth_l1_loss(v, F.pad(t, (0, 1)), beta=0.04)
    return pose + 0.22 * pair + 1.1 * view


def main(clips, parent, root, epochs, bs, replay, control, styled):
    assert not control or replay
    if styled:
        from looks import training_styles

        assert replay and not control
    seed = 61342 if replay else 61341
    torch.manual_seed(seed)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train = load(clips)
    val = load(clips, True)
    m = Video().cuda().to(memory_format=torch.channels_last)
    prev = torch.load(parent, map_location="cpu", weights_only=True)["model"]
    if replay:
        from fit_rgb import load as static_dataset

        static, unused = static_dataset(replay)
        del unused
        m.load_state_dict(prev)
    else:
        warm = torch.load(root / "video_view.pt", map_location="cpu", weights_only=True)
        assert warm["parent"] == sha(parent.with_name("encoder.pt"))
        m.encoder.load_state_dict(
            {
                k[8:]: v
                for k, v in prev.items()
                if k.startswith("encoder.") and not k.startswith("encoder.view.")
            }
            | {"view." + k: v for k, v in warm["model"].items()}
        )
        m.decoder.load_state_dict(
            {k[7:]: v for k, v in prev.items() if k.startswith("decode.")}
        )
    opt = torch.optim.AdamW(
        [
            dict(params=a.parameters())
            for a in [
                m.encoder.view,
                m.encoder.segment,
                m.encoder.readout,
                m.decoder,
                m.dynamics,
            ]
        ],
        lr=0.001,
        weight_decay=0.001,
        fused=True,
    )
    n = len(train[0])
    steps = math.ceil(n / bs)
    path = root / "last.pt"
    cfg = dict(
        parent=sha(parent),
        clips=sha(clips),
        view=sha(root / "video_view.pt") if not replay else None,
        seed=seed,
        batch=bs,
        epochs=epochs,
    )
    if replay:
        cfg.update(replay=sha(replay / "complete.json"))
    if control:
        cfg.update(no_replay_gradient=True)
    if styled:
        cfg["styled"] = True
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda"])
    for e in range(len(history), epochs):
        m.train()
        tot = torch.zeros(6, device="cuda")
        mix_loss = torch.zeros((), device="cuda")
        start = time.monotonic()
        for j, idx in enumerate(torch.randperm(n, device="cuda").split(bs)):
            k = e * steps + j
            lr = min(1, (k + 10) / 160) * (
                0.06 + 0.94 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2
            )
            for group, base in zip(
                opt.param_groups, [0.00017, 0.0006, 0.0007, 0.0011, 0.0013]
            ):
                group["lr"] = base * lr
            opt.zero_grad(set_to_none=True)
            style = training_styles(len(idx), k) if styled else None
            L, v = loss(m, *batch(train, idx, style=style), k == 0)
            L.backward()
            if replay:
                # Consume identical sampling draws. Encoder contains no running-stat layers.
                with torch.set_grad_enabled(not control):
                    rec = revisit(m, static, len(idx))
                if not control:
                    rec.backward()
                mix_loss += len(idx) * rec.detach()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            tot += len(idx) * v
            if j % 200 == 0:
                print(
                    "clip",
                    e + 1,
                    j + 1,
                    steps,
                    L.item(),
                    v[3].item(),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        sec = time.monotonic() - start
        stats = evaluate(m, val, len(val[0]) if e == epochs - 1 else 1536)
        history.append(
            dict(
                epoch=e + 1,
                step=(e + 1) * steps,
                seconds=sec,
                ms=1000 * sec / steps,
                training=(tot / n).tolist(),
                replay=float(mix_loss / n),
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                val=stats,
            )
        )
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
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert all(
            torch.equal(ck["model"][k], v.cpu()) for k, v in m.state_dict().items()
        )
        save(root / "encoder.pt", m.encoder.state_dict())
        atomic_json(root / "epochs.json", history)
        print("epoch", e + 1, round(sec, 2), stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("clips", "parent", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--replay", type=Path)
    p.add_argument("--control", action="store_true")
    p.add_argument("--styled", action="store_true")
    main(**vars(p.parse_args()))
