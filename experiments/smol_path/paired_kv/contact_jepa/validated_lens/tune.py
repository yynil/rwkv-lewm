"""Fine tune video JEPA only from approved synchronized RGB clips."""

import argparse
import json
import time
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from bank import sha, atomic_json
from jeplan import load_net
from train_dynamics import forward, err
from train_view import save


def checked(folder, base):
    d = json.loads((folder / "accepted.json").read_text())
    assert d["base"] == sha(base)
    if "balanced" in d:
        assert d["balanced"] == sha(Path(__file__).with_name("balanced.py"))
    for file in ["optics", "curate"]:
        assert d[file] == sha(Path(__file__).with_name(file + ".py"))
    for kind in ["contact", "replay"]:
        meta = d[kind]
        f = folder / (kind + ".pt")
        assert meta["hash"] == sha(f)
        data = torch.load(f, weights_only=True, map_location="cpu", mmap=True)
        n = meta["kept"]
        assert n > 0 and n + meta["rejected"] == meta["raw"]
        assert (
            data["rgb"].shape == (n, 3, 2, 96, 96, 3)
            and data["rgb"].dtype == torch.uint8
        )
        assert data["id"].unique().numel() == n
        assert all(
            len(v) == n and (k == "rgb" or v.isfinite().all()) for k, v in data.items()
        )
        yield {k: v.cuda() for k, v in data.items() if k != "id"}


def objective(m, a, b, probe):
    # All views use the same trainable weights. The camera targets supervise
    # only the view branch and are never presented to the policy or predictor.
    def fetch(key):
        return torch.cat([a[key], b[key]])

    rgb = fetch("rgb").flatten(0, 1)
    captured = []
    hook = m.encoder.view.register_forward_hook(
        lambda _, inputs, value: captured.append(value)
    )
    try:
        p, z, pair, _, g = m.views(rgb)
    finally:
        hook.remove()
    size = len(a["cmd"])
    scale = torch.tensor([48.0, 48.0, 9.0, 9.0, 48.0, 48.0], device="cuda")
    ref = fetch("pose").flatten(0, 1)
    residual = (pair - ref[:, None]) * scale

    def smooth(r):
        return F.smooth_l1_loss(r, torch.zeros_like(r), beta=0.12)

    fused = smooth((p - ref) * scale)
    indiv = smooth(residual)
    sep = residual.detach()
    sev = torch.stack([sep[:, :, :4].norm(dim=2), sep[:, :, 4:].norm(dim=2)], 2)
    confidence = F.smooth_l1_loss(g, -2 * (0.13 + sev).log(), beta=0.4)
    latent = smooth(25 * (z - fetch("z").flatten(0, 1)))
    view = smooth(captured[0] - fetch("cam").reshape(-1, 9))
    z = z.view(-1, 3, 192)

    def predict(ds, c):
        pred = forward(m, c, ds["cmd"])
        gt = ds["future"] - ds["z"][:, None, 2:3]
        return err(pred, gt) + 0.8 * err(
            pred - pred.mean(1, keepdim=True), gt - gt.mean(1, keepdim=True)
        )

    future = predict(a, z[:size]) + 0.35 * predict(b, z[size:])
    if probe:
        grad = torch.autograd.grad(
            future,
            [m.encoder.view.cnn[1].weight, m.gate[0].weight, m.dynamics[0].weight],
            retain_graph=True,
        )
        assert all(t.isfinite().all() and t.norm() > 0 for t in grad)
        print(
            "future gradients", *[round(float(t.norm()), 6) for t in grad], flush=True
        )
    total = (
        fused
        + 0.43 * indiv
        + 0.105 * confidence
        + 0.16 * latent
        + 0.35 * future
        + 0.17 * view
    )
    return total, torch.stack(
        [total, fused, indiv, confidence, latent, future, view]
    ).detach()


def fit(base, folder, root, epochs):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(781002)
    root.mkdir(parents=True, exist_ok=True)
    src, old = checked(folder, base)
    print("verified", len(src["cmd"]), len(old["cmd"]), flush=True)
    m = load_net(base)
    parts = [m.encoder.view, m.gate, m.dynamics]
    for p in parts:
        p.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW(
        [dict(params=p.parameters()) for p in parts], weight_decay=0.001, fused=True
    )
    cfg = dict(
        base=sha(base),
        manifest=sha(folder / "accepted.json"),
        epochs=epochs,
        seed=781002,
    )
    path = root / "last.pt"
    history = []
    if path.exists():
        c = torch.load(path, map_location="cpu", weights_only=True)
        assert c["config"] == cfg
        m.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        torch.set_rng_state(c["rng"])
        torch.cuda.set_rng_state(c["cuda"])
        history = c["history"]
    bs = 48
    steps = math.ceil(max(len(src["cmd"]), len(old["cmd"])) / bs)

    def draws(ds):
        n = len(ds["cmd"])
        return torch.cat(
            [
                torch.randperm(n, device="cuda"),
                torch.randint(n, (steps * bs - n,), device="cuda"),
            ]
        ).split(bs)

    def at(d, j):
        return {k: v[j] for k, v in d.items()}

    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    for ep in range(len(history), epochs):
        sums = torch.zeros(7, device="cuda")
        t = time.monotonic()
        for j, (idx, chosen) in enumerate(zip(draws(src), draws(old), strict=True)):
            k = ep * steps + j
            rate = min(1, (k + 8) / 100) * (
                0.08 + 0.92 * (1 + math.cos(math.pi * k / (epochs * steps))) / 2
            )
            for group, lr in zip(
                opt.param_groups, [0.000077, 0.0014, 0.00011], strict=True
            ):
                group["lr"] = lr * rate
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(m, at(src, idx), at(old, chosen), k == 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            sums += stats
            if j % 200 == 0:
                print(
                    "train",
                    ep + 1,
                    j + 1,
                    round(time.monotonic() - t, 2),
                    stats.tolist(),
                    flush=True,
                )
        torch.cuda.synchronize()
        history.append(
            dict(
                epoch=ep + 1,
                steps=(ep + 1) * steps,
                train=(sums / steps).tolist(),
                ms=1000 * (time.monotonic() - t) / steps,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                base_MiB=allocated / 2**20,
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
        check = torch.load(path, map_location="cpu", weights_only=True)
        assert all(
            torch.equal(check["model"][k], v.cpu()) and v.isfinite().all()
            for k, v in m.state_dict().items()
        )
        print("epoch", history[-1], flush=True)
        atomic_json(root / "epochs.json", history)
    print("complete", history[-1]["steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("base", "folder", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    fit(**vars(parser.parse_args()))
