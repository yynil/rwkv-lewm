"""Shared RGB encoder with learned per-view confidence. Both cameras are optional at test time."""

import torch
from torch import nn
from torch.nn import functional as F
from video_fit import Video


class Stereo(Video):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(23, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2)
        )

    def views(self, images):
        b, v = images.shape[:2]
        p, z, cam, w = self.encoder(images.flatten(0, 1))
        mean = w.mean((-2, -1)) * torch.tensor([45.0, 350.0], device=w.device)
        score = torch.cat(
            [
                cam,
                p,
                mean,
                w.square().mean((-2, -1)) / (w.mean((-2, -1)) + 1.0e-5),
                w.amax((-2, -1)),
                w.flatten(2).sum(-1).add(1).log(),
            ],
            1,
        ).detach()
        gate = self.gate(score).reshape(b, v, 2)
        prob = gate.softmax(1)
        # Independent confidence weights for the T block and end effector.
        p = p.reshape(b, v, 6)
        z = z.reshape(b, v, -1)
        center = (prob[:, :, :1] * p[:, :, :2]).sum(1)
        orientation = F.normalize((prob[:, :, :1] * p[:, :, 2:4]).sum(1), dim=1)
        hand = (prob[:, :, 1:] * p[:, :, 4:]).sum(1)
        return (
            torch.cat([center, orientation, hand], 1),
            (prob.mean(2, keepdim=True) * z).sum(1),
            p,
            z,
            gate,
        )
