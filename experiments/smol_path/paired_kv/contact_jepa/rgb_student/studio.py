"""External, time-coherent multiview renderer. Inaccessible to the policy worker."""

from pathlib import Path
import os
import ctypes
import math
import functools
import torch
import numpy as np


@functools.lru_cache(maxsize=1)
def library():
    lib = ctypes.CDLL(str(Path(os.environ["PUSHT_STUDIO"]).resolve(strict=True)))
    lib.render.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.render.restype = ctypes.c_int
    return lib


def render(world, params, goal=False, side=96, aa=2, style=None):
    assert (
        world.shape[-1] == 5
        and params.shape[-1] == 13
        and params.shape[:-1] == world.shape[:-1]
    )
    assert (
        world.device == params.device
        and world.is_cuda
        and world.dtype == params.dtype == torch.float32
    )
    assert aa in (2, 3) and world.device.index == torch.cuda.current_device()
    w = world.contiguous()
    p = params.contiguous()
    rgb = torch.empty(
        (*w.shape[:-1], side, side, 3), device=w.device, dtype=torch.uint8
    )
    n = w.numel() // 5
    assert 0 < n * side * side < 2**29
    args = (
        w.data_ptr(),
        p.data_ptr(),
        rgb.data_ptr(),
        n,
        side,
        int(goal),
        aa,
        torch.cuda.current_stream().cuda_stream,
    )
    if style is None:
        err = library().render(*args)
    else:
        assert (
            style.device == world.device
            and style.shape == (*world.shape[:-1], 16)
            and style.dtype == torch.float32
        )
        style = style.contiguous()
        fn = library().styled
        fn.argtypes = library().render.argtypes + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        err = fn(*args, style.data_ptr())
    if err:
        raise RuntimeError(f"CUDA render returned {err}")
    return rgb


def load(folder, val=False):
    with np.load(folder) as d:
        sel = (d["seeds"] % 10 == 0) == val
        return tuple(
            torch.from_numpy(d[k][sel]).cuda() for k in ("world", "actions", "labels")
        )


def draw(batch, device="cuda", rng=None):
    return torch.rand(batch, 16, device=device, generator=rng) * 2 - 1


def cameras(u, t, kind="train"):
    # t in simulator steps. A camera sample defines one continuous path.
    m = u[:, None, :]
    t = t.reshape(len(u), -1)
    phase = m[..., 14] * math.pi
    move = (
        0.5 * (m[..., 15] + 1)
        if kind == "train"
        else (1.0 if kind in ["moving", "unseen"] else 0.0)
    )
    rate = 0.075 if kind != "unseen" else 0.115
    w = rate * t + phase
    mv = move * w.sin()
    m2 = move * w.cos()
    azimuth = m[..., 0] * math.pi + 0.26 * mv
    tilt = (m[..., 1] + 1) * 17.5 + mv * 3
    roll = 15 * m[..., 2] + m2 * 3
    d = 4.45 + 0.93 * m[..., 3] + mv * 0.16
    x = m[..., 4] * 0.039 + m2 * 0.025
    y = m[..., 5] * 0.039 + mv * 0.025
    k = m[..., 6] * 0.060 + 0 * t
    zoom = 0.974 + 0.047 * m[..., 12] + 0.015 * mv
    if kind != "train":
        tilt = 17.5 + 15 * m[..., 1] + 3 * mv
        if kind == "pinhole":
            k = k * 0
        if kind in ["barrel", "cushion"]:
            k = (0.032 + 0.022 * m[..., 6].abs()) * (
                1 if kind == "barrel" else -1
            ) + t * 0
        if kind == "unseen":
            tilt = 42 + 3 * m[..., 1] + mv * 2
            k = m[..., 6].sign() * (0.070 + 0.018 * m[..., 6].abs()) + 0 * t
    gain = 0.785 + 0.134 * m[..., 7] + 0.044 * mv
    rgb = [gain + 0.052 * m[..., i] for i in (8, 9, 10)]
    return torch.stack(
        [
            azimuth,
            tilt * (math.pi / 180),
            roll * (math.pi / 180),
            d,
            x,
            y,
            k,
            *rgb,
            m[..., 11] * 0.098 + 0.018 * mv,
            m[..., 13] * 0.098 + 0.018 * m2,
            zoom,
        ],
        -1,
    )


def targets(p):
    # Auxiliary camera supervision on synthetic training clips only. A single
    # reference plane cannot exactly undo parallax or reveal occluded surfaces.
    a, b, r, d, dx, dy, k, *_ = p.unbind(-1)
    h = 6 / 256
    vx, vy = a.cos(), a.sin()
    c, s = r.cos(), r.sin()
    dd = d - b.cos() * h
    scale = d * p[..., 12] / dd
    px = b.sin() * vx / dd
    py = b.sin() * vy / dd
    f = b.cos() - 1
    xx, xy, yy = 1 + f * vx * vx, f * vx * vy, 1 + f * vy * vy
    A = scale * (c * xx + s * xy) + dx * px
    B = scale * (c * xy + s * yy) + dx * py
    C = scale * (c * xy - s * xx) + dy * px
    D = scale * (c * yy - s * xy) + dy * py
    angle = torch.atan2(B - C, A + D)
    xx = angle.cos() * A - angle.sin() * C
    yy = angle.sin() * B + angle.cos() * D
    xy = angle.cos() * B - angle.sin() * D
    x = dx + scale * h * b.sin() * (c * vx + s * vy)
    y = dy + scale * h * b.sin() * (c * vy - s * vx)
    return torch.stack(
        [
            24 * x,
            24 * y,
            angle * 12 / math.pi,
            20 * px,
            20 * py,
            5 * (xx - 1),
            5 * (yy - 1),
            10 * xy,
            k / 0.06,
        ],
        -1,
    )
