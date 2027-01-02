"""Render the same static tabletop in both cameras and every teacher frame."""

from pathlib import Path
import argparse
import torch
from studio import render, draw
from looks import parameters
import curate
from bank import sha, atomic_json
import json


def exposure_ok(x, s, p, style):
    # Recompute every pixel from a second, neutral-gain pass. The second
    # pass keeps the geometry and the print fixed, and turns off the ISP.
    b, t = x.shape[:2]
    pp = p.clone()
    pp[:, :, 7:10] = 1
    pp[:, :, 10:12] = 0
    paper = style.clone()
    paper[:, :, 7] = 0
    neutral = render(s, pp, style=paper)
    vals = []
    y = (torch.arange(96, device="cuda") + 0.5) / 48 - 1
    for pix, raw, q, h in zip(
        x.flatten(0, 1).split(192),
        neutral.flatten(0, 1).split(192),
        p.flatten(0, 1).split(192),
        style.flatten(0, 1).split(192),
        strict=True,
    ):
        light = (
            1
            + q[:, 10, None, None] * y[None, None, :]
            + q[:, 11, None, None] * y[None, :, None]
        )
        a = raw.float() * light[..., None] * q[:, None, None, 7:10]
        means = (a[:, :, :, 0] + 2 * a[:, :, :, 1] + a[:, :, :, 2]).unsqueeze(-1) * 0.25
        tint = torch.stack([1 + h[:, 8], 1 + h[:, 14], 1 - h[:, 8]], 1)
        exposure = h[:, 7, None, None] * (
            1
            - h[:, 10, None, None]
            * (y[None, :, None].square() + y[None, None, :].square())
        )
        corrected = means + h[:, 11, None, None, None] * (a - means)
        corrected = 255 * (
            corrected * tint[:, None, None] * exposure[..., None] / 255
        ).clamp_min(0.001).pow(h[:, 9, None, None, None])
        expected = torch.where(h[:, 7, None, None, None] > 0, corrected, a)
        vals.append(
            ((pix.float() - expected).abs().amax((1, 2, 3)) <= 2.4)
            & (pix.amax((1, 2, 3)) < 255)
            & (pix.amin((1, 2, 3)) > 0)
        )
    return torch.cat(vals).view(b, t).all(1)


class Tabletop:
    def __init__(self):
        self.gen = torch.Generator(device="cuda").manual_seed(33029)
        self.style = None
        self.counts = [0, 0]
        self.original = curate.audited

    def __call__(self, s, p):
        base, flags = self.original(s, p)
        n, t = s.shape[:2]
        if t == 3:
            assert self.style is None
            d = draw(n // 2, rng=self.gen)
            self.style = parameters(d, torch.zeros(n // 2, 1, device="cuda"), "train")[
                :, 0
            ]
            self.style[:, 12:14] = 0
            # Share an unchanging print and a smooth, achromatic local exposure.
            # Use a neutral table for 50% of histories. Every colour transform
            # belongs to a camera and never changes the positions of the print.
            colored = d[:, 0] >= 0
            self.style[:, 0] = torch.where(colored, 1 + (d[:, 4] > 0).float(), 0.0)
            self.style[:, 7] = torch.where(colored, 0.907 + 0.095 * d[:, 7], 0.0)
            self.counts[0] += len(colored)
            self.counts[1] += int(colored.sum())
            style = self.style.repeat_interleave(2, 0)
        else:
            assert self.style is not None and t == 7 and n % len(self.style) == 0
            style = self.style.repeat_interleave(n // len(self.style), 0)
            # Reference RGB retains the physical print but not the camera tone curve.
            style[:, 7] = 0
            self.style = None
        style = style[:, None].expand(-1, t, -1)
        x = render(s, p, style=style)
        flags["same_print"] = (style[:, :, :7] == style[:, :1, :7]).all((1, 2))
        flags["repeat_rgb"] = (x == render(s, p, style=style)).all((1, 2, 3, 4))
        flags["tone"] = exposure_ok(x, s, p, style)
        flags["plain_match"] = (style[:, 0, 0] > 0) | ((base == x).all((1, 2, 3, 4)))
        return x, flags


def run(base, branches, clips, out):
    table = Tabletop()
    curate.audited = table
    try:
        curate.build(base, branches, clips, out)
        assert table.style is None
    finally:
        curate.audited = table.original
    manifest = out / "accepted.json"
    v = json.loads(manifest.read_text())
    v["balanced"] = sha(Path(__file__))
    v["generated"], v["printed"] = table.counts
    atomic_json(manifest, v)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for f in ("base", "branches", "clips", "out"):
        p.add_argument(f, type=Path)
    run(**vars(p.parse_args()))
