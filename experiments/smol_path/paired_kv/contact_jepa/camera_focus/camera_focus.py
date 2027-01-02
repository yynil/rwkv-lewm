"""Synthetic finite aperture and translation in world coordinates."""

import ctypes as c
import math
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from bank import atomic_json
import studio
from optics import geometry

# Order and physical ranges fixed before the first rollout.
MODES = "clear lateral foreaft planar center near far missed hunting combined".split()
D = 3.8
SCALE = 0.92
ANGLE = 30.0
APERTURE = 0.125


@lru_cache(maxsize=1)
def library():
    dll = c.CDLL(os.environ["PUSHT_FOCUS"])
    dll.aperture.argtypes = [c.c_void_p] * 3 + [
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_int,
    ]
    dll.aperture.restype = c.c_int
    return dll


def capture(s, p, rays=24, style=None, side=96):
    assert s.shape[:-1] == p.shape[:-1] and p.shape[-1] == 17 and s.shape[-1] == 5
    assert s.dtype == p.dtype == torch.float32 and s.is_cuda and s.device == p.device
    assert s.device.index == torch.cuda.current_device()
    s, p = s.contiguous(), p.contiguous()
    n = s.numel() // 5
    assert 0 < n * side * side < 2**29 and 4 <= rays <= 1024 and rays % 2 == 0
    if style is not None:
        assert (
            style.device == s.device
            and style.dtype == s.dtype
            and style.shape == (*s.shape[:-1], 16)
        )
        style = style.contiguous()
    out = torch.empty(
        (*s.shape[:-1], side, side, 3), dtype=torch.uint8, device=s.device
    )
    err = library().aperture(
        s.data_ptr(),
        p.data_ptr(),
        out.data_ptr(),
        n,
        rays,
        torch.cuda.current_stream().cuda_stream,
        style.data_ptr() if style is not None else None,
        side,
    )
    if err:
        raise RuntimeError(f"aperture kernel {err}")
    return out


def settings(first, n, kind, t=None):
    assert kind in MODES
    if t is None:
        t = torch.arange(300, device="cuda")
    p = (
        torch.tensor(
            [
                math.pi / 2,
                math.radians(ANGLE),
                0,
                D,
                0,
                0,
                0,
                0.84,
                0.84,
                0.84,
                0,
                0,
                SCALE,
                0,
                0,
                0,
                D,
            ],
            device="cuda",
        )
        .expand(n, len(t), 17)
        .clone()
    )
    # Independent of the objects and policy. Each start always sees the same
    # path at a given step. X and Y are parallel to the table, Z is fixed.
    phase = torch.as_tensor(
        np.stack(
            [
                np.random.default_rng(i + 133791).uniform(-np.pi, np.pi, 3)
                for i in range(first, first + n)
            ]
        ),
        device="cuda",
        dtype=torch.float32,
    )
    if kind in ("lateral", "planar", "combined"):
        p[..., 13] = 0.11 * torch.sin(t * 2 * math.pi / 64 + phase[:, :1])
    if kind in ("foreaft", "planar", "combined"):
        p[..., 14] = 0.11 * torch.sin(t * 2 * math.pi / 83 + phase[:, 1:2])
    if kind in ("center", "near", "far", "missed", "hunting", "combined"):
        p[..., 15] = APERTURE
        if kind in ("hunting", "combined"):
            p[..., 16] = (
                D - 0.34 + 0.93 * torch.cos(t * 2 * math.pi / 54 + phase[:, 2:3])
            )
        else:
            p[..., 16] = {
                "center": D,
                "near": D - 0.36,
                "far": D + 0.36,
                "missed": 2.55,
            }[kind]
    return p


def relative(s, p):
    state = s.clone()
    shift = p[..., 13:15] * 256
    state[..., :2] -= shift
    state[..., 3:] -= shift
    return state


def spread(xyz, p):
    # Radius of the geometric circle of confusion in 96px RGB, no radial warp.
    a, b = p[..., 0], p[..., 1]
    q = (xyz[..., :2] - 256) / 256 - p[..., 13:15]
    depth = (
        p[..., 3]
        + (a.cos() * q[..., 0] + a.sin() * q[..., 1]) * b.sin()
        - b.cos() * xyz[..., 2] / 256
    )
    return p[..., 3] * p[..., 12] * 48 * p[..., 15] * (1 / depth - 1 / p[..., 16]).abs()


def test(out):
    torch.set_num_threads(1)
    s = torch.tensor(
        [
            [208.0, 231.0, 0.23, 354.0, 334.0],
            [301.0, 132.0, 1.62, 208.0, 157.0],
            [263.0, 306.0, 2.9, 319.0, 253.0],
        ],
        device="cuda",
    )
    data = {}
    shots = {}
    for mode in MODES:
        p = settings(55000000, len(s), mode)
        assert (p[:, :, :13] == p[:, :1, :13]).all()
        assert (p[..., 13:15].abs() <= 0.11001).all() and p[..., 13:15].diff(
            dim=1
        ).abs().max() < 0.011
        assert p[..., 16].diff(dim=1).abs().max() < 0.11
        cam = p[:, ::30]
        states = s[:, None].expand(-1, cam.shape[1], -1)
        x = capture(states, cam)
        assert (
            torch.equal(x, capture(states, cam))
            and int(x.min()) > 0
            and int(x.max()) < 255
        )
        shots[mode] = x
        ref = capture(states, cam, rays=192)
        err = (x.float() - ref.float()).abs()
        data[mode] = {
            "mae": float(err.mean()),
            "max_abs": float(err.max()),
            "p999": float(torch.quantile(err.flatten(), 0.999)),
        }
        assert err.mean() < 0.55 and data[mode]["p999"] < 18.0
        if not cam[..., 15].any():
            pin = studio.render(states, cam[..., :13])
            if mode == "clear":
                assert torch.equal(x, pin)
            assert not cam[..., 16].diff().abs().any()
            # Independent pinhole projection + actual RGB values at all six witnesses.
            u = relative(states, cam).flatten(0, 1)
            uv, _, valid = geometry(u, cam[..., :13].flatten(0, 1))
            ix = ((uv[:, [8, 9, 10, 11, 12, 29]] + 1) * 48).floor().long()
            got = x.flatten(0, 1)[
                torch.arange(len(ix), device="cuda")[:, None], ix[:, :, 1], ix[:, :, 0]
            ].float()
            expect = (
                torch.tensor([[119, 136, 153]] * 5 + [[65, 105, 225]], device="cuda")
                * 0.84
            )
            assert (
                valid.all() and ((got - expect).abs().amax(2) < 4).float().mean() > 0.94
            )
        print(mode, data[mode], flush=True)
    assert not torch.equal(shots["clear"], shots["lateral"]) and not torch.equal(
        shots["near"], shots["far"]
    )
    # A planar edge in focus stays sharp. Swap focus to the other end
    # of the table and the edge spread must reverse.
    state = s[:1]
    edges = []
    for m in ("near", "far"):
        p = settings(1, 1, m)[:, 0]
        x = capture(state, p, side=384, rays=192)[0, :, :, 1].float()
        left = x[:, :65]
        large = []
        for y in [
            int(384 * 0.5 * (1 + 0.92 * math.cos(math.pi / 6) * v * D / (D + 0.5 * v)))
            for v in (-0.72, 0.72)
        ]:
            large.append(float(left[y - 2 : y + 3].diff(dim=-1).abs().amax(1).mean()))
        edges.append(large)
    print("near/far rim slopes", edges)
    assert edges[0][0] > edges[1][0] * 1.4 and edges[1][1] > edges[0][1] * 1.4
    data["rim_slopes"] = edges
    atomic_json(Path(out), data)


if __name__ == "__main__":
    import sys

    test(sys.argv[1])
