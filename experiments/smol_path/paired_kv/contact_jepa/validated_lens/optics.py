"""Validated continuous RGB camera streams for the tilted PushT board.
No data labels, commands, renderer or camera settings are needed at inference.
"""

import math
import torch
from studio import draw, render


def paths(u, t, steep=True):
    # Two physical cameras with independent orbits. Shared matte scene, no blackout.
    # t is the integer simulator step. Intrinsics and sensor white balance are fixed.
    a = u[:, None]
    phase = math.pi * a[..., 9] + (0.069 + 0.045 * a[..., 10]) * t
    sn, cs = phase.sin(), phase.cos()
    high = (a[..., 11] < 0.52) if steep else torch.zeros_like(sn, dtype=torch.bool)
    tilt = torch.where(
        high, 42 + 4.5 * a[..., 1] + 2 * sn, 18 + 15 * a[..., 1] + 2.6 * sn
    )
    lens = torch.where(
        high, (0.079 + 0.012 * a[..., 6].abs()) * a[..., 6].sign(), 0.058 * a[..., 6]
    )
    exp = (0.78 + 0.115 * a[..., 7]) * (
        1 + 0.055 * (phase * 1.09 + 2.1 * a[..., 8]).sin()
    )
    values = [
        math.pi * a[..., 0] + 0.24 * sn,
        tilt * math.pi / 180,
        (15 * a[..., 2] + 2.6 * cs) * math.pi / 180,
        4.45 + 0.93 * a[..., 3],
        0.041 * a[..., 4],
        0.041 * a[..., 5],
        lens,
        exp * (1 + 0.036 * a[..., 8]),
        exp,
        exp * (1 - 0.036 * a[..., 8]),
        0.069 * a[..., 12],
        0.069 * a[..., 13],
        0.971 + 0.046 * a[..., 14],
    ]
    return torch.stack([q + 0 * t for q in values], -1)


def reference(n, steps):
    return torch.tensor(
        [0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.85, 0.85, 0.85, 0.0, 0.0, 0.90],
        device="cuda",
    ).expand(n, steps, -1)


def project(points, p):
    # Independent forward projection from world XYZ to distorted pixel centers.
    theta, tilt, roll, d, dx, dy, k, *_ = p.unbind(-1)
    v = torch.stack([theta.cos(), theta.sin()], -1)[:, None]
    xy = (points[:, :, :2] - 256) / 256
    h = points[:, :, 2] / 256
    y = (xy * v).sum(-1)
    depth = d[:, None] + tilt.sin()[:, None] * y - tilt.cos()[:, None] * h
    R = torch.stack([roll.cos(), roll.sin(), -roll.sin(), roll.cos()], -1).reshape(
        -1, 2, 2
    )
    local = (
        xy + ((tilt.cos()[:, None] - 1) * y + tilt.sin()[:, None] * h)[:, :, None] * v
    )
    orig = (
        torch.bmm(local, R.transpose(1, 2))
        * (p[:, 3:4] * p[:, 12:13] / depth)[:, :, None]
        + p[:, None, 4:6]
    )
    # Clamp runaway points beyond the sensor. Invalid points never enter training.
    r0 = orig.norm(dim=-1)
    r = r0.clamp_max(1.42)
    for _ in range(6):
        r = (
            r
            - (r * (1 + k[:, None] * r.square()) - r0)
            / (1 + 3 * k[:, None] * r.square()).clamp_min(0.25)
        ).clamp(0, 1.42)
    uv = orig / (1 + k[:, None, None] * r[:, :, None].square())
    residual = (
        (uv * (1 + k[:, None, None] * uv.square().sum(-1, keepdim=True)) - orig)
        .abs()
        .amax((1, 2))
    )
    return uv, depth.min(1).values, residual


def geometry(s, p):
    # T outline and top-face witnesses, puck contour and center.
    T = torch.tensor(
        [
            [-60.0, 0],
            [60, 0],
            [60, 30],
            [15, 30],
            [15, 120],
            [-15, 120],
            [-15, 30],
            [-60, 30],
            [-42, 15],
            [0, 15],
            [42, 15],
            [0, 53],
            [0, 96],
        ],
        device=s.device,
    )
    co, si = s[:, 2].cos(), s[:, 2].sin()
    R = torch.stack([co, si, -si, co], 1).view(-1, 2, 2)
    block = T @ R + s[:, None, :2]
    w = torch.arange(16, device=s.device) * (math.pi / 8)
    hand = 15 * torch.stack([w.cos(), w.sin()], -1) + s[:, None, 3:]
    hand = torch.cat([hand, s[:, None, 3:]], 1)
    xy = torch.cat([block, hand], 1)
    z = torch.cat(
        [torch.full_like(block[:, :, :1], 10), torch.full_like(hand[:, :, :1], 16)], 1
    )
    pts = torch.cat([torch.cat([xy, z], 2), torch.cat([xy, 0 * z], 2)], 1)
    uv, depth, residual = project(pts, p)
    within = (uv.abs().amax((1, 2)) < 0.9583) & (residual < 1e-4) & (depth > 1.0)
    # Positive Jacobian over the whole square sensor, and every ray points down.
    r = (
        (2**0.5)
        * (1 + 2 * p[:, 6].abs() + p[:, 4:6].abs().amax(1))
        / (p[:, 3] * p[:, 12])
    )
    valid = (1 + 6 * p[:, 6] > 0.40) & (p[:, 1].cos() - p[:, 1].sin().abs() * r > 0.08)
    return uv, within, valid


def camera_ok(p):
    a = p[:, :, 1] * 180 / math.pi
    k = p[:, :, 6]
    z = p[:, :, 12]
    roll = p[:, :, 2].abs() * 180 / math.pi
    d = p[:, :, 3]
    valid = (
        (a >= 0)
        & (a <= 49)
        & (roll <= 18.1)
        & (d >= 3.5)
        & (d <= 6.01)
        & (k.abs() <= 0.092)
        & (z >= 0.89)
        & (z <= 1.03)
        & (p[:, :, 4:6].abs().amax(2) <= 0.045)
    ).all(1)
    light = (
        (p[:, :, 7:10].amin(2) > 0.55)
        & (p[:, :, 7:10].amax(2) < 0.98)
        & (p[:, :, 10:12].abs().sum(2) < 0.15)
    ).all(1)
    continuous = (p[:, :, 0:3].diff(dim=1).abs().amax((1, 2)) < 0.037) & (
        p[:, :, 7:10].diff(dim=1).abs().amax((1, 2)) < 0.011
    )
    fixed = p[:, :, [3, 4, 5, 6, 10, 11, 12]]
    continuous = continuous & ((fixed - fixed[:, :1]).abs().amax((1, 2)) < 1e-6)
    return valid, light, continuous


def exposure_and_witnesses(rgb, p, uv):
    n = len(p)
    # Compare the image with known matte surfaces at projected points. Increase
    # tolerance for 2x antialiasing and boundary occlusion, never replace a pixel.
    xy = uv[:, [8, 9, 10, 11, 12, 29]]
    ix = ((xy + 1) * 48).floor().long().clamp(0, 95)
    got = rgb[
        torch.arange(n, device=p.device)[:, None], ix[:, :, 1], ix[:, :, 0]
    ].float()
    gain = p[:, None, 7:10] * (
        1 + (((ix + 0.5) / 48 - 1) * p[:, None, 10:12]).sum(2, keepdim=True)
    )
    base = torch.tensor([[119, 136, 153]] * 5 + [[65, 105, 225]], device=p.device)
    diff = (got - base * gain).abs().amax(2)
    solid = ((diff[:, :5] < 6).sum(1) >= 4) & (diff[:, 5] < 10)
    # Background check across the sensor, including the photometric gradient.
    # Classify table, rim and exterior by analytical ray intersections independent
    # of the RGB renderer. Omit sites near either moving body.
    grid = (torch.arange(3, 96, 7, device=p.device) + 0.5) / 48 - 1
    gx, gy = torch.meshgrid(grid, grid, indexing="xy")
    g = torch.stack([gx.flatten(), gy.flatten()], 1)
    pix = rgb[:, 3::7, 3::7].reshape(n, -1, 3).float()
    u = (
        g[None] * (1 + p[:, 6, None, None] * g.square().sum(1)[None, :, None])
        - p[:, None, 4:6]
    ) / (p[:, 3] * p[:, 12])[:, None, None]
    sn, cs = p[:, 2].sin(), p[:, 2].cos()
    rot = torch.stack([cs, sn, -sn, cs], 1).view(-1, 2, 2)
    v = torch.stack([p[:, 0].cos(), p[:, 0].sin()], 1)[:, None]
    q = torch.bmm(u, rot)
    along = (q * v).sum(-1)
    c, s = p[:, 1, None].cos(), p[:, 1, None].sin()
    pos = (
        p[:, 3, None, None]
        * (c[:, :, None] * q + ((1 - c) * along)[:, :, None] * v)
        / (c - s * along)[:, :, None]
    )
    edge = pos.abs().amax(-1) * 256
    shade = torch.where(edge > 254, 219.0, torch.where(edge > 248, 184.0, 249.0))
    ref = (
        shade[:, :, None]
        * p[:, None, 7:10]
        * (1 + (g[None] * p[:, None, 10:12]).sum(2, keepdim=True))
    )
    flat = (pix - ref).abs().amax(2) < 1.5
    background = flat.float().mean(1) > 0.81
    lo = rgb.amin((1, 2, 3))
    hi = rgb.amax((1, 2, 3))
    exposure = (hi < 255) & (lo > 0) & (hi.float() - lo.float() > 65)
    return exposure, solid, background


def check(states, cams, frames):
    assert frames.dtype == torch.uint8 and frames.shape == (
        *states.shape[:2],
        96,
        96,
        3,
    )
    assert cams.shape == (*states.shape[:2], 13)
    b, t = states.shape[:2]
    s, p = states.flatten(0, 1), cams.flatten(0, 1)
    uv, visible, optics = geometry(s, p)
    bounds, light, temporal = camera_ok(cams)
    exposure, solid, background = exposure_and_witnesses(frames.flatten(0, 1), p, uv)

    def reduce(x):
        return x.reshape(b, t).all(1)

    return dict(
        finite=torch.isfinite(states).all((1, 2)) & torch.isfinite(cams).all((1, 2)),
        optics=bounds & reduce(optics),
        light=light,
        continuous=temporal,
        inside=reduce(visible),
        exposure=reduce(exposure),
        subject=reduce(solid),
        photometry=reduce(background),
    )


def passed(flags):
    return torch.stack(list(flags.values())).all(0)


def test():
    torch.manual_seed(511)
    n = 256
    s = (
        torch.tensor([220, 235.0, 0.3, 312, 226], device="cuda")
        .expand(n, 3, -1)
        .clone()
    )
    p = paths(draw(n), torch.arange(3, device="cuda")[None])
    x = render(s, p)
    ok = passed(check(s, p, x))
    print(
        "accepted", int(ok.sum()), {k: int(v.sum()) for k, v in check(s, p, x).items()}
    )
    assert ok.float().mean() > 0.70
    s, p, x = s[ok][:10].clone(), p[ok][:10].clone(), x[ok][:10].clone()
    x[0, 1] = 132
    x[1, 1] = 255
    x[2, 1] = 0
    x[3, 1] = x[3, 1].flip(0)
    x[4, 2] = x[4, 2] // 2
    p[5, :, 6] = -0.2
    p[6, 2, 0] += 1.2
    p[7, 2, 7:10] *= 0.7
    s[8, :, 0] = 520
    s[9, :, 0] = float("nan")
    print("faults", passed(check(s, p, x)).tolist())
    assert not passed(check(s, p, x)).any()


if __name__ == "__main__":
    test()
