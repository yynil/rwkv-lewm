"""RGB-only modules. No simulator, calibration file, OpenCV or teacher dependency."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def grid(side=96):
    t = (torch.arange(side, dtype=torch.float32) + 0.5) * 2 / side - 1
    y, x = torch.meshgrid(t, t, indexing="ij")
    return torch.stack([x, y], -1)


def transform(param):
    # Normalized forward projective family for a learned spatial transformer.
    dx, dy, angle, p, q = param[:, :5].float().unbind(1)
    angle = angle * (math.pi / 12)
    co, si = angle.cos(), angle.sin()
    if param.shape[1] >= 8:
        # Rotation times a symmetric linear map. Allows anisotropic foreshortening.
        xx, yy, xy = param[:, 5:8].float().unbind(1)
        sxx, syy, sxy = 1 + 0.2 * xx, 1 + 0.2 * yy, 0.10 * xy
        a, b = co * sxx + si * sxy, co * sxy + si * syy
        c, d = -si * sxx + co * sxy, -si * sxy + co * syy
    else:
        a, b, c, d = co, si, -si, co
    return torch.stack(
        [a, b, dx / 24, c, d, dy / 24, 0.05 * p, 0.05 * q, torch.ones_like(dx)],
        dim=1,
    ).reshape(-1, 3, 3)


def apply(H, points):
    flat = points.reshape(len(points), -1, 2)
    uv = torch.bmm(flat, H[:, :, :2].transpose(1, 2)) + H[:, :, 2][:, None]
    return (uv[:, :, :2] / uv[:, :, 2:].clamp_min(0.2)).reshape_as(points)


def invert(m):
    return torch.linalg.inv_ex(m.float())[0]


def normrgb(x):
    x = x.float().permute(0, 3, 1, 2)
    return x / x.mean((2, 3), keepdim=True).clamp_min(1.0)


def contrast(x):
    g = x.mean(1, keepdim=True)
    return ((F.avg_pool2d(g, 5, 1, 2, count_include_pad=False) - g) * 16).clamp(
        -1.5, 1.5
    )


class ViewNet(nn.Module):
    def __init__(self, wide=False, lens=False):
        super().__init__()
        self.wide = wide
        self.cnn = nn.Sequential(
            nn.PixelUnshuffle(4),
            nn.Conv2d(16, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 36, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 9 if lens else (8 if wide else 5)),
        )

    def forward(self, rgb):
        return self.cnn(contrast(rgb)).float()
