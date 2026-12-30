"""Exercise the original LeRobot path and the replacement with synthetic observations."""

import argparse
from pathlib import Path

import torch
from models import create
from verify_pair import duplicate_inputs
from inputs import Spatial


def check(assets, device="cpu"):
    torch.set_num_threads(4)
    torch.manual_seed(1252)
    encoder = Spatial().eval().requires_grad_(False)
    a, b = create(encoder, assets, device).values()
    a.eval()
    b.eval()
    v = torch.randn(2, 64, 960, dtype=torch.bfloat16, device=device)
    w = torch.randn(2, 16, 192, device=device)
    p = torch.randn(2, 2, device=device)
    actions = torch.randn(2, 50, 2, device=device)
    noise = torch.randn(2, 50, 32, device=device)
    times = torch.tensor([0.2, 0.8], device=device)
    valid = torch.arange(50, device=device)[None, :] < torch.tensor([[50], [12]], device=device)
    denom = valid.sum() * 2
    with torch.no_grad():
        with duplicate_inputs(a, b):
            ref = a.plan(v, None, p, noise.clone())
            alt = b.plan(v, w, p, noise.clone())
            torch.testing.assert_close(ref, alt, atol=0, rtol=0)
        mask, cache = b.cache(v, w, p)
        assert mask.shape == (2, 113)
        changed = w.clone()
        changed[:, 6, 0] += 1
        _, other = b.cache(v, changed, p)
        for layer in range(16):
            for attr in ("keys", "values"):
                x = getattr(cache.layers[layer], attr)
                assert x.shape == (2, 5, 113, 64)
                assert torch.equal(x, getattr(other.layers[layer], attr)) == (layer != 6)
    with duplicate_inputs(a, b):
        loss = a(v, None, p, actions, valid, noise, times) / denom
        replay = b(v, w, p, actions, valid, noise, times) / denom
        torch.testing.assert_close(loss, replay, atol=0, rtol=0)

        def grads(net, y):
            return torch.autograd.grad(
                y,
                [x for k, x in net.parameters_for_sft().items() if not k.startswith("state_proj.")],
                retain_graph=True,
            )

        left, right = grads(a, loss), grads(b, replay)
        assert len(left) == len(right) == 153
        assert all(torch.equal(x, y) for x, y in zip(left, right, strict=True))
    for m, taps in [(a, None), (b, w)]:
        m.zero_grad(set_to_none=True)
        val = m(v, taps, p, actions, valid, noise, times) / denom
        val.backward()
        assert all(
            x.grad is not None and torch.isfinite(x.grad).all()
            for x in m.parameters_for_sft().values()
        )
        assert m.flow.state_proj.weight.grad.norm() > 0
    print(
        "Passed 16-layer routing, identical-prefix plans and joint loss, 153 replay gradients and both state projections"
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("assets", type=Path)
    args.add_argument("--device", default="cpu")
    opts = args.parse_args()
    check(opts.assets, opts.device)
