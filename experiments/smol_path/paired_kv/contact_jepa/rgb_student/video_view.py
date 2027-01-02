"""Initialize the RGB camera branch using independent ray-cast scenes."""

from pathlib import Path
import argparse
import math
import time
import torch
from torch.nn import functional as F
from studio import render, load, cameras, draw, targets
from viewnet import ViewNet, normrgb
from train_view import save
from bank import sha


def main(clips, parent, out, steps):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(61461)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    states = load(clips)[0].flatten(0, 1)
    val = load(clips, True)[0][:2048, 2]
    model = ViewNet(True, True).cuda().to(memory_format=torch.channels_last)
    ck = torch.load(parent, map_location="cpu", weights_only=True)
    init = model.state_dict()
    for k, w in init.items():
        ref = ck["view." + k]
        w.zero_()
        w[: len(ref)].copy_(ref)
    model.load_state_dict(init)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0006, weight_decay=0.002, fused=True
    )

    def batch(x):
        c = cameras(draw(len(x)), torch.zeros(len(x), device="cuda"))[:, 0]
        return render(x, c), targets(c)

    rgb, y = batch(val)
    start = time.monotonic()
    print(
        "video",
        torch.cuda.get_device_name(),
        len(states),
        rgb.shape,
        rgb.float().std().item(),
        flush=True,
    )
    for j in range(steps):
        opt.param_groups[0]["lr"] = (
            0.00068
            * min(1, (j + 8) / 200)
            * (0.08 + 0.92 * (0.5 + 0.5 * math.cos(j * math.pi / steps)))
        )
        img, t = batch(states[torch.randint(len(states), (224,), device="cuda")])
        opt.zero_grad(set_to_none=True)
        pred = model(normrgb(img))
        L = F.smooth_l1_loss(pred, t, beta=0.05)
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if (j + 1) % 500 == 0 or j + 1 == steps or not j:
            with torch.no_grad():
                vv = torch.cat([model(normrgb(b)) for b in rgb.split(256)])
                print(
                    "view",
                    j + 1,
                    round(time.monotonic() - start, 2),
                    L.item(),
                    (vv - y).abs().mean(0).tolist(),
                    flush=True,
                )
    save(
        out / "video_view.pt",
        dict(model=model.state_dict(), step=steps, parent=sha(parent)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("clips", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--steps", type=int, default=7000)
    main(**vars(p.parse_args()))
