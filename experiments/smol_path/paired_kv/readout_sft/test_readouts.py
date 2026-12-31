"""Small CPU tests for routing, leakage and pairing checks."""

import copy
from types import SimpleNamespace

import torch

from protocol import ARMS, RMS, validate_streams
from readouts import RoutedReadout, pack


def smoke():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7301)
        w = torch.randn(2, 16, 192)
        h, z = w[:, 15].clone(), w[:, 1].clone()
        assert torch.equal(pack("B", None, h)[:, 7], h)
        pair = pack("C", None, h, z)
        assert torch.equal(pair[:, 8], h) and torch.equal(pair[:, 9], z)
        mats = SimpleNamespace(lift=torch.randn(960, 192), unpool=torch.randn(3072, 192))
        raw = torch.randn(2, 113, 960)
        scale = torch.rand(2, 113, 1)
        raw_alt, scale_alt = raw.clone(), scale.clone()
        raw_alt[:, :64] *= 10
        scale_alt[:, :64] += 7
        for arm in ARMS:
            router = RoutedReadout(mats, arm, RMS)
            src = pack(arm, w, h, z)
            features = router(src)
            out = router.layer(raw, scale, features, 5)
            assert out.shape == raw.shape and torch.isfinite(out).all()
            assert torch.equal(out, router.layer(raw_alt, scale_alt, features, 5)) == (arm != "A")
            assert torch.equal(out, router.layer(raw, scale, features, 0)) == (arm in ("B", "C"))
            if arm in ("B", "C"):
                alt = router(pack(arm, w, h, z.roll(1, 0)))
                assert torch.equal(features[:, :64:2], alt[:, :64:2])
                assert torch.equal(features[:, 1:64:2], alt[:, 1:64:2]) == (arm == "B")
                assert torch.equal(features[:, 64:], alt[:, 64:])
                assert not torch.equal(features, router(pack(arm, w, h.roll(1, 0), z)))
            out.sum().backward()
            assert torch.isfinite(router.delta.grad).all() and router.delta.grad.norm() > 0
    rows = [
        dict(
            step=2,
            count=2,
            loss=1.0,
            lr=1e-6,
            stream="a" * 64,
            grad=1.0,
            max_grad=2.0,
            clip=0.0,
            seconds=1.0,
            peak_MiB=10,
        )
    ]
    validate_streams(rows, rows)
    for field, bad in (("stream", "b" * 64), ("loss", float("nan")), ("lr", 1.0), ("clip", 2.0)):
        mismatch = copy.deepcopy(rows)
        mismatch[0][field] = bad
        try:
            validate_streams(mismatch, rows)
        except AssertionError:
            continue
        raise RuntimeError("Invalid training evidence accepted")


def test_smoke():
    smoke()


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    smoke()
    print("Readout tests passed")
