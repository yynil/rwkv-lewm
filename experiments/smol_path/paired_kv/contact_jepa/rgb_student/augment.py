"""Generate a second view of the same rendered state. Never used by the policy."""

import torch
from torch.nn import functional as F
from viewnet import apply, transform, invert


def parameters(u, kind):
    # u is uniform in [-1,1]. Test transforms are fixed within each episode.
    B = len(u)
    t = u[:, :5].clone()
    light = u[:, 5:11].clone()
    if kind == "train":
        t[:, :2] *= 1.15
        t[:, 2] *= 1.10
        t[:, 3:] *= 1.15
        flag = (u[:, 11] + 1) * 0.5
        t[flag < 0.2] = 0
        t[(flag >= 0.2) & (flag < 0.32), 2:] = 0
        t[(flag >= 0.32) & (flag < 0.45), :2] = 0
        t[flag < 0.65, 3:] = 0
        mask = u[:, 12] > -0.5
    else:
        if kind not in ("shift", "mixed"):
            t[:, :2] = 0
        if kind not in ("rotation", "mixed"):
            t[:, 2] = 0
        if kind not in ("tilt", "mixed"):
            t[:, 3:] = 0
        if kind in ("shift", "rotation"):
            t[:, :3] = (t[:, :3].abs() * 0.55 + 0.45) * t[:, :3].sign()
        if kind == "tilt":
            t[:, 3:] = (0.55 * t[:, 3:].abs() + 0.45) * t[:, 3:].sign()
        mask = torch.full(
            (B,), kind in ("lighting", "mixed"), device=u.device, dtype=torch.bool
        )
    return t, light, mask


def wide_camera(t):
    # Mix original views, larger planar perturbations and tilted pinhole views.
    # The camera generator is used only during training.
    r = torch.rand(len(t), 8, device=t.device)
    n = torch.zeros_like(t[:, :3])
    large = (r[:, 0] >= 0.34) & (r[:, 0] < 0.54)
    pin = r[:, 0] >= 0.54
    t[large, :] = (r[large, 1:6] * 2 - 1) * 2.08
    a = 2 * torch.pi * r[:, 1]
    angle = r[:, 2] * (39 * torch.pi / 180)
    depth = 3.4 + 2.0 * r[:, 3]
    x, y = a.cos(), a.sin()
    t[pin, 3] = (x * angle.sin() / depth / 0.05)[pin]
    t[pin, 4] = (y * angle.sin() / depth / 0.05)[pin]
    t[pin & (r[:, 4] < 0.5), :3] = 0
    delta = angle.cos() - 1
    n[pin] = torch.stack(
        [delta * x * x / 0.2, delta * y * y / 0.2, delta * x * y / 0.10], 1
    )[pin]
    return torch.cat((t, n), 1)


def generate(rgb, u, coords, kind="train", wide=False):
    t, lighting, mask = parameters(u, kind)
    if wide:
        t = (
            wide_camera(t)
            if kind == "train"
            else torch.cat((t, torch.zeros_like(t[:, :3])), 1)
        )
    xyz = coords.expand(len(t), -1, -1, -1)
    source = apply(invert(transform(t)), xyz)
    img = (
        F.grid_sample(
            rgb.float().permute(0, 3, 1, 2) - 255,
            source,
            align_corners=False,
            padding_mode="zeros",
        )
        + 255
    )
    gain = 0.70 + 0.13 * lighting[:, :1] + 0.056 * lighting[:, 1:4]
    shading = 1 + (xyz * lighting[:, None, None, 4:6]).sum(3) * 0.105
    changed = img * gain[:, :, None, None] * shading[:, None]
    result = torch.where(mask[:, None, None, None], changed, img)
    return result.round().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1), t


def draw(B, device):
    return torch.rand(B, 13, device=device) * 2 - 1
