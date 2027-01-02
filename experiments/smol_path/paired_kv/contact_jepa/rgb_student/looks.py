"""World-locked textures, photographic looks, and evaluation-only JPEG."""

from io import BytesIO
import numpy as np
import torch
from studio import draw

LOOKS = ("warm", "cool", "background", "mix", "novel", "jpeg")


def parameters(u, t, kind):
    # Film-style tone, warm/cool balance, exposure, vignetting, saturation,
    # spatially varying read noise. The same profile is used across each video.
    assert kind in (*LOOKS, "train")
    q = u[:, None, :]
    t = t.reshape(len(u), -1)
    full = torch.ones_like(t)
    col = q[..., 8] * 0.116
    level = 0.93 + 0.134 * q[..., 7]
    texture = (q[..., 0] > 0).float() + 1
    if kind == "train":
        # 20% clean, 15% background, 15% tone only, 50% both.
        texture = texture * (q[..., 15] >= -0.3)
        level = level * (
            ((q[..., 15] < -0.3) & (q[..., 15] >= -0.6)) | (q[..., 15] >= 0.0)
        )
    elif kind in ("warm", "cool"):
        texture *= 0
        col = (0.087 + 0.025 * q[..., 8]) * (1 if kind == "warm" else -1)
    elif kind == "background":
        level *= 0
    elif kind in ("novel", "jpeg"):
        texture = texture * 0 + 3
    fields = [
        texture,
        q[..., 1] * torch.pi,
        q[..., 2] * 101,
        q[..., 3] * 102,
        58 + 21 * q[..., 4],
        17 + 8 * q[..., 5],
        q[..., 6],
        level,
        col,
        1 + 0.18 * q[..., 9],
        0.078 + 0.063 * q[..., 10],
        0.99 + 0.21 * q[..., 11],
        2.6 + 2.3 * q[..., 12],
        torch.frac((q[..., 13] + 1) * 0.5 + 0.381966 * t).abs(),
        0.026 * q[..., 14],
        q[..., 15],
    ]
    return torch.stack([x * full for x in fields], -1)


def training_styles(batch, step, kind="train"):
    # This stream never consumes the RNG used for samples, cameras or replay.
    rng = torch.Generator(device="cuda").manual_seed(7520000 + step)
    pa = parameters(
        draw(batch, rng=rng),
        torch.arange(3, device="cuda")[None].expand(batch, -1),
        kind,
    )
    pb = parameters(
        draw(batch, rng=rng),
        torch.tensor([0, 1, 2, 4], device="cuda")[None].expand(batch, -1),
        kind,
    )
    return torch.cat([pa, pb], 1)


def compressed(images, quality=68, subsampling=2):
    from PIL import Image

    batch = []
    for sample in images:
        buf = BytesIO()
        Image.fromarray(sample).save(
            buf, format="JPEG", quality=quality, subsampling=subsampling
        )
        buf.seek(0)
        with Image.open(buf) as img:
            batch.append(np.array(img.convert("RGB")))
    return np.stack(batch)
