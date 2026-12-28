"""Real model tests for unbroken gradients, activation replay and strict data pairing."""

import os
import numpy as np
import torch
from curriculum import (
    ROOT,
    HORIZONS,
    LENGTHS,
    BATCH,
    STEPS,
    TimeSIG,
    SIGReg,
    hm,
    forced,
    multiscale,
    schedule,
)
from pair import writejson


def schedule_check():
    n = 0
    for ep, t in enumerate(LENGTHS, 1):
        plan = list(schedule(ep))
        ids = np.concatenate([q for q, a in plan])
        assert all(0 <= a <= t - 64 and len(q) == BATCH for q, a in plan)
        assert np.array_equal(np.sort(ids), np.arange(0, 1536 * 256, t))
        assert all(np.array_equal(q, r) and a == b for (q, a), (r, b) in zip(plan, schedule(ep)))
        n += len(plan)
    assert n == STEPS


def sig_check():
    z = torch.randn(19, 7, 12, requires_grad=True)
    a, b = [torch.Generator().manual_seed(49317) for _ in range(2)]
    p = TimeSIG(17, 64)(z, a)
    q = SIGReg(17, 64)(z, b)
    torch.testing.assert_close(p, q)
    torch.testing.assert_close(torch.autograd.grad(p, z)[0], torch.autograd.grad(q, z)[0])
    assert torch.equal(a.get_state(), b.get_state())


def check_model(name):
    m = hm.Model(name, "cpu").eval().requires_grad_(False)
    for layer in m.dynamics.layers:
        mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
        mod[-1].bias.fill_(0.25)
        mod[-1].weight.normal_(0, 0.008)
    for n in (64, 128, 256):
        x = torch.randn(1, n, 192, requires_grad=True)
        u = torch.randn(1, n, 10, requires_grad=True)
        out, s = forced(m, x, u, True)
        g = torch.randn_like(out[:, -1])
        (out[:, -1] * g).sum().backward()
        assert x.grad[:, : n // 2].norm() > 0 and all(
            v.grad is not None for layer in s for v in layer
        )
        # Two connected calls vs one uninterrupted call with the same actions.
        with torch.no_grad():
            ref = m.dynamics(x, cond=m.action_encoder(u))[0]
            torch.testing.assert_close(ref, out, rtol=0.025, atol=0.015)
    z = torch.randn(1, 72, 192, requires_grad=True)
    a = torch.randn(1, 71, 10, requires_grad=True)
    p = multiscale(m, z, a, 7, True)
    pg = torch.autograd.grad(p.sum(), (z, a))
    q = multiscale(m, z, a, 7, False)
    qg = torch.autograd.grad(q.sum(), (z, a))
    torch.testing.assert_close(p, q)
    for x, y in zip(pg, qg):
        torch.testing.assert_close(x, y)
    assert pg[0][:, :7].norm() > 0 and pg[0][:, -1].norm() > 0
    used = {i + 7 for i in HORIZONS}
    assert all((pg[0][:, i].abs().sum() > 0).item() == (i in used) for i in range(8, 72))
    return dict(seam=float(pg[0][:, :7].norm()), terminal=float(pg[0][:, -1].norm()))


if __name__ == "__main__":
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    schedule_check()
    sig_check()
    result = {}
    for name in hm.ARMS:
        result[name] = check_model(name)
        print(name, result[name])
    writejson(ROOT / "results/gradient.json", result)
