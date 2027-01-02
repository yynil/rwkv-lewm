"""Trainable RGB perception path. All inputs at inference are NHWC uint8 RGB."""

import torch
from torch import nn
from torch.nn import functional as F
from viewnet import ViewNet, normrgb, grid, apply, transform


def mlp(n, h, k):
    return nn.Sequential(
        nn.Linear(n, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, k)
    )


class Seg(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 12, 1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 2, 1),
        )

    def forward(self, img):
        # Intensity and global per-channel gain invariance. No colour thresholds.
        x = img / img.mean(1, keepdim=True).clamp_min(0.02) - 1
        return self.net(x * 10).float()


def pose_norm(v):
    return torch.cat((v[:, :2] / 256 - 1, v[:, 2:4], v[:, 4:] / 256 - 1), 1)


def pose_xy(v):
    return torch.cat(((v[:, :2] + 1) * 256, v[:, 2:4], (v[:, 4:] + 1) * 256), 1)


class Encoder(nn.Module):
    def __init__(self, wide=False, lens=False):
        super().__init__()
        self.view = ViewNet(wide, lens)
        self.segment = Seg()
        self.register_buffer("coord", grid(), persistent=False)
        self.readout = mlp(7, 128, 4)
        self.project = nn.Sequential(
            nn.Linear(13, 192), nn.SiLU(), nn.Linear(192, 192), nn.LayerNorm(192)
        )

    def moments(self, w):
        # Pool the two learned maps into centroids and second/third order features.
        size = len(w)
        weights = w.view(size, 2, -1)
        p = weights / weights.sum(-1, keepdim=True).clamp_min(0.01)
        center = p @ self.coord.view(-1, 2)
        grid_xy = (self.coord.view(1, -1, 2) - center[:, 0:1]) * 7
        x, y = grid_xy.unbind(-1)
        xx, yy, xy = x * x, y * y, x * y
        m = torch.stack([xx, xy, yy, xx * x, xx * y, yy * x, yy * y], 1)
        features = torch.bmm(m, p[:, 0].unsqueeze(-1)).squeeze(-1)
        return center, features

    def forward(self, rgb):
        b = len(rgb)
        x = normrgb(rgb)
        view = self.view(x)
        maps = self.segment(x).sigmoid()
        # An RGB-conditioned neural spatial transformer, with no supplied warp.
        canon = apply(transform(view), self.coord.expand(b, -1, -1, -1))
        if view.shape[1] == 9:
            # A radial coordinate predicted from RGB. No lens parameters enter.
            k = 0.06 * view[:, 8, None, None, None].clamp(-1.6, 1.6)
            flat = canon
            for _ in range(4):
                canon = flat / (1 + k * canon.square().sum(-1, keepdim=True)).clamp(
                    0.75, 1.55
                )
        weights = F.grid_sample(maps.square(), canon, align_corners=False)
        center, features = self.moments(weights)
        features = features.clamp(-3, 3)
        o = self.readout(features)
        pose = torch.cat(
            [
                center[:, 0] + o[:, :2] / 40,
                F.normalize(o[:, 2:], dim=1, eps=1.0e-5),
                center[:, 1],
            ],
            1,
        )
        z = self.project(torch.cat((pose, features), 1))
        return pose, z, view, weights


class TrainModel(nn.Module):
    def __init__(self, wide=False, lens=False):
        super().__init__()
        self.encoder = Encoder(wide, lens)
        self.predict = mlp(192 + 8, 384, 192)
        self.decode = mlp(192, 192, 6)

    def forward(self, rgb, cmd):
        pose, z, view, weights = self.encoder(rgb)
        za, zb, zf = z.chunk(3)
        pred = self.predict(torch.cat((za, cmd.flatten(1) / 256 - 1), 1))
        return pose, z, view, weights, pred, self.decode(z), self.decode(pred)
