"""Learn a spatial transformer purely from synthetic pairs before joint pose training."""

import argparse
import math
import os
import time
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from viewnet import ViewNet, normrgb, grid
from augment import generate, draw


def save(p, obj):
    with open(p.with_suffix(".part"), "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p.with_suffix(".part"), p)


def main(folder, out, wide):
    torch.manual_seed(8012)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train = []
    val = []
    for p in sorted(folder.glob("*.npz"))[:12]:
        with np.load(p) as d:
            x = d["rgb"][:, 0]
            v = d["val"]
            train.append(x[~v])
            val.append(x[v])
    x = torch.as_tensor(np.concatenate(train), device="cuda")
    v = torch.as_tensor(np.concatenate(val), device="cuda")
    coords = grid().cuda()
    model = ViewNet(wide).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.002, fused=True, weight_decay=0.003
    )
    epochs = 16 if wide else 8
    steps = 500
    B = 256
    start = time.monotonic()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(54389)
        v, tv = generate(v, draw(len(v), "cuda"), coords, "mixed", wide=wide)
    print(
        "device", torch.cuda.get_device_name(), "view pairs", len(x), len(v), flush=True
    )
    for e in range(epochs):
        model.train()
        for j in range(steps):
            i = e * steps + j
            lr = (
                0.0017
                * min(1, (i + 1) / 100)
                * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * i / (epochs * steps))))
            )
            opt.param_groups[0]["lr"] = lr
            u = draw(B, "cuda")
            im, y = generate(
                x[torch.randint(len(x), (B,), device="cuda")], u, coords, wide=wide
            )
            opt.zero_grad(set_to_none=True)
            pred = model(normrgb(im))
            loss = F.smooth_l1_loss(pred, y, beta=0.035)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            if i % 200 == 0:
                print(i, loss.item(), time.monotonic() - start, flush=True)
        model.eval()
        with torch.no_grad():
            yp = torch.cat([model(normrgb(b)) for b in v.split(B)])
            err = (yp - tv).abs()
            print(
                "view",
                e + 1,
                "mean",
                err.mean(0).tolist(),
                "p90",
                err.quantile(0.90, dim=0).tolist(),
                "s",
                time.monotonic() - start,
                flush=True,
            )
            save(
                out / "view.pt",
                dict(
                    model=model.state_dict(),
                    epoch=e + 1,
                    steps=(e + 1) * steps,
                    mean=err.mean(0).cpu(),
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wide", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    main(a.folder, a.out, a.wide)
