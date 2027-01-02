"""Form paired sharp/focus RGB training clips with the same future reference teacher."""

import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from bank import sha
from camera_focus import capture, relative
from curate import audited
from optics import camera_ok, geometry, reference, project
from studio import targets
from viewnet import transform, apply


def draw(n):
    t = torch.arange(-2, 1, device="cuda")[None]
    u = torch.rand(n, 19, device="cuda") * 2 - 1
    a = u[:, None]
    omega = (0.085 + 0.026 * a[..., 7]) * t
    d = 4.05 + 0.48 * a[..., 0]
    tilt = math.pi / 180 * (28 + 15 * a[..., 1])
    az = math.pi / 2 + torch.where(a[..., 2] < 0.1, 0.55, math.pi) * a[..., 3]
    gain = 0.824 + 0.067 * a[..., 4]
    amp = torch.where(a[..., 12] < -0.28, 0.0, 0.106 + 0.048 * a[..., 5])
    x = amp * torch.sin(omega + math.pi * a[..., 8])
    y = amp * torch.cos(omega * 0.82 + math.pi * a[..., 9])
    aperture = 0.103 + 0.04 * a[..., 14]
    r = torch.where(
        a[..., 6] < -0.2,
        0.931 + 0.30 * a[..., 10],
        0.943 + 0.282 * (omega + math.pi * a[..., 11]).sin(),
    )
    values = [
        az,
        tilt,
        0.143 * a[..., 13],
        d,
        0.0,
        0.0,
        0.0,
        gain + 0.018 * a[..., 16],
        gain,
        gain - 0.018 * a[..., 16],
        0.023 * a[..., 17],
        0.023 * a[..., 18],
        0.957 + 0.055 * a[..., 15],
        x,
        y,
        aperture,
        r * d,
    ]
    return torch.stack([v + 0.0 * x for v in values], 2)


def labels(p):
    # The training warp maps the 6-unit reference plane to the sensor.
    # For camera translation t it is H @ [I|-t], then renormalized.
    old = targets(p[..., :13])
    h = transform(old.flatten(0, 1)).view(*old.shape[:2], 3, 3)
    shift = p[..., 13:15]
    u = h[..., 2] - (h[..., :2] * shift[:, :, None, :]).sum(-1)
    div = u[..., 2:3]
    ans = old.clone()
    ans[..., :2] = 24 * u[..., :2] / div
    ans[..., 3:5] /= div
    ans[..., 5:7] = (old[..., 5:7] + 5) / div - 5
    ans[..., 7:8] /= div
    return ans


def validate(p):
    bounds, light, steady = camera_ok(p[..., :13])
    return dict(
        optics=bounds,
        light=light,
        steady=steady,
        finite=torch.isfinite(p).all((1, 2)),
        distance=(p[..., 13:15].abs().amax((1, 2)) < 0.16),
        speed=(p[..., 13:15].diff(dim=1).abs().amax((1, 2)) < 0.019),
        focus=((p[..., 16] / p[..., 3] > 0.62) & (p[..., 16] / p[..., 3] < 1.25)).all(
            1
        ),
        continuity=(p[..., 16].diff(dim=1).abs().amax(1) < 0.15),
        radius=((p[..., 15] >= 0) & (p[..., 15] <= 0.15)).all(1)
        & (p[..., 15].diff(dim=1).abs().amax(1) < 1e-6),
    )


def audit_images(s, p, sharp, blur):
    n, t = s.shape[:2]
    flags = validate(p)
    rel = relative(s, p).flatten(0, 1)
    uv, inside, valid = geometry(rel, p[..., :13].flatten(0, 1))
    flags["optics"] &= valid.reshape(n, t).all(1)
    flags["inside"] = inside.reshape(n, t).all(1)
    # Upper bound on blur over the T prism and cylinder. Reject a clip even
    # when only the blurred support could cross the sensor boundary.
    a, b, d = p[..., 0], p[..., 1], p[..., 3]
    axis = torch.stack((a.cos(), a.sin()), -1)
    o = p[..., 13:15]
    q1 = ((s[..., :2] / 256 - 1 - o) * axis).sum(-1)
    q2 = ((s[..., 3:] / 256 - 1 - o) * axis).sum(-1)
    lo = d + b.sin() * torch.minimum(q1 - 0.53, q2 - 0.06) - b.cos() * 0.063
    hi = d + b.sin() * torch.maximum(q1 + 0.53, q2 + 0.06)
    inv = 1 / p[..., 16]
    blur_max = (
        p[..., 15]
        * p[..., 3]
        * p[..., 12]
        * torch.maximum((1 / lo - inv).abs(), (1 / hi - inv).abs())
    )
    bound = uv.abs().amax((1, 2)).reshape(n, t)
    flags["margin"] = ((bound + blur_max < 0.99) & (lo > 1)).all(1)
    # At least 4/5 T probes and the cylinder center retain their own colours
    # at independent forward-projected locations in BOTH camera variants.
    idx = ((uv[:, [8, 9, 10, 11, 12, 29]] + 1) * 48).floor().long().clamp(0, 95)
    q = p.flatten(0, 1)
    tint = q[:, None, 7:10] * (
        1 + (((idx + 0.5) / 48 - 1) * q[:, None, 10:12]).sum(2, keepdim=True)
    )
    base = torch.tensor([[119, 136, 153]] * 5 + [[65, 105, 225]], device="cuda") * tint
    for label, img, limit in (("sharp", sharp, 8), ("blur", blur, 42)):
        pix = img.flatten(0, 1)[
            torch.arange(len(idx), device="cuda")[:, None], idx[..., 1], idx[..., 0]
        ]
        err = (pix - base).abs().amax(2)
        good = ((err[:, :5] < limit).sum(1) >= 4) & (err[:, 5] < limit)
        flags[label + "_subject"] = good.reshape(n, t).all(1)
        flags[label + "_exposure"] = (img.amin((1, 2, 3, 4)) > 0) & (
            img.amax((1, 2, 3, 4)) < 255
        )
    pc = p.clone()
    pc[..., 15] = 0
    flags["repeat"] = (capture(s, pc) == sharp).all((1, 2, 3, 4)) & (
        capture(s, p) == blur
    ).all((1, 2, 3, 4))
    neutral = p.clone()
    neutral[..., 7:10] = 1
    neutral[..., 10:12] = 0
    g = (torch.arange(96, device="cuda") + 0.5) / 48 - 1
    gain = p[:, :, None, None, 7:10] * (
        1
        + g[None, None, None, :, None] * p[:, :, None, None, 10:11]
        + g[None, None, :, None, None] * p[:, :, None, None, 11:12]
    )
    for label, img in (("blur", blur), ("sharp", sharp)):
        if label == "sharp":
            neutral[..., 15] = 0
        flags[label + "_tone"] = (capture(s, neutral) * gain - img).abs().amax(
            (1, 2, 3, 4)
        ) < 1.6
    return flags


def tests():
    torch.manual_seed(61003)
    p = draw(96)
    ref_label = labels(p)
    pts = (
        torch.tensor(
            [[206.0, 248.0, 6.0], [306.0, 285.0, 6.0], [110.0, 326.0, 6.0]],
            device="cuda",
        )[None]
        .expand(288, -1, -1)
        .clone()
    )
    base = (pts[..., :2] - 256) / 256
    pts[..., :2] -= 256 * p[..., 13:15].reshape(-1, 1, 2)
    uv, _, _ = project(pts, p[..., :13].flatten(0, 1))
    err = (apply(transform(ref_label.flatten(0, 1)), base) - uv).abs().max()
    assert err < 2e-5, err
    s = (
        torch.tensor([245.0, 210.0, 0.28, 350.0, 235.0], device="cuda")
        .expand(96, 3, -1)
        .clone()
    )
    clear = p.clone()
    clear[..., 15] = 0
    x, y = capture(s, clear), capture(s, p)
    valid = torch.stack(list(audit_images(s, p, x, y).values())).all(0)
    assert int(valid.sum()) >= 65
    s, p, x, y = [v[valid][:10].clone() for v in (s, p, x, y)]
    x[0, 0] = 0
    y[1, 1] = 255
    y[2, 2] = y[2, 2].flip(0)
    y[3, 1, 2, 3, 1] += 1
    p[4, 2, 13] += 0.18
    p[5, 1, 16] *= 0.5
    p[6, 2, 15] = 0.6
    s[7, :, 0] = 620
    p[8, 1, 7] *= 0.5
    x[9, 0] = x[9, 0] // 2
    assert not torch.stack(list(audit_images(s, p, x, y).values())).all(0).any()
    return {
        "plane_max_error": float(err),
        "faults_rejected": 10,
        "valid": int(valid.sum()),
    }


def groups(teacher, world, action, selected, tag):
    values = {}
    counts = {}
    branches = world.shape[1]
    for i in range(0, len(selected), 96):
        ix = selected[i : i + 96]
        n = len(ix)
        s = torch.as_tensor(world[ix], device="cuda", dtype=torch.float32)
        a = torch.as_tensor(action[ix], device="cuda", dtype=torch.float32)
        assert (s[:, :, :3] == s[:, :1, :3]).all() and (
            a[:, :, :2] == a[:, :1, :2]
        ).all()
        flags = {"commands": (torch.isfinite(a) & (a >= 0) & (a <= 512)).all((1, 2, 3))}
        # Every target remains in the already validated reference view.
        ref, check = audited(s.flatten(0, 1), reference(n * branches, 7))
        flags.update(
            {"teacher_" + k: v.reshape(n, branches).all(1) for k, v in check.items()}
        )
        p = draw(n)
        pc = p.clone()
        pc[..., 15] = 0
        past = s[:, 0, :3]
        sharp = capture(past, pc)
        blur = capture(past, p)
        flags.update(audit_images(past, p, sharp, blur))
        keep = torch.stack(list(flags.values())).all(0)
        for k, v in flags.items():
            counts[k] = counts.get(k, 0) + (~v).long().sum()
        y = ref.view(n, branches, 7, 96, 96, 3)[keep]
        b = len(y)
        if b == 0:
            continue
        frames = torch.cat((y[:, 0, :3], y[:, :, [3, 4, 6]].flatten(1, 2)), 1)
        latent = [teacher.encoder(x)[:2] for x in frames.flatten(0, 1).split(384)]
        pose, z = [torch.cat(v).reshape(b, 3 + 3 * branches, -1) for v in zip(*latent)]
        batch = dict(
            id=torch.as_tensor(ix, device="cuda")[keep],
            sharp=sharp[keep],
            blur=blur[keep],
            cmd=a[keep],
            cam=labels(p)[keep],
            pose=pose[:, :3],
            z=z[:, :3],
            future=z[:, 3:].reshape(b, branches, 3, -1),
        )
        for k, v in batch.items():
            values.setdefault(k, []).append(v)
        if i % 3072 == 0:
            print(tag, i, flush=True)
    h = hashlib.sha256()
    final = {}
    for k, rows in values.items():
        final[k] = torch.cat(rows)
        assert final[k].isfinite().all()
        for x in rows:
            h.update(x.cpu().numpy())
        rows.clear()
    n = len(final["cmd"])
    assert final["id"].unique().numel() == n and n > 5000
    meta = dict(
        raw=len(selected),
        kept=n,
        rejected=len(selected) - n,
        counts={k: int(v) for k, v in counts.items()},
        fingerprint=h.hexdigest(),
        checked_frames=len(selected) * (6 + 7 * branches),
    )
    print(tag, n, meta["counts"], flush=True)
    return final, meta


@torch.no_grad()
def build(teacher, branches, clips):
    check = tests()
    torch.manual_seed(61407)
    meta = dict(
        aug_seed=61407,
        test=check,
        branches=sha(branches),
        clips=sha(clips),
        source=sha(Path(__file__)),
        lens=sha(Path(__file__).with_name("aperture.cu")),
        camera=sha(Path(__file__).with_name("camera_focus.py")),
    )
    rng = np.random.default_rng(61407)
    with np.load(branches) as src:
        ix = rng.permutation(np.flatnonzero(~src["val"]))[:12288]
        contact, meta["contact"] = groups(
            teacher, src["world"], src["cmd"], ix, "contact"
        )
    with np.load(clips) as src:
        ix = rng.permutation(np.flatnonzero(src["seeds"] % 10 != 0))[:12288]
        replay, meta["replay"] = groups(
            teacher, src["world"][:, None], src["actions"][:, None], ix, "replay"
        )
    return contact, replay, meta
