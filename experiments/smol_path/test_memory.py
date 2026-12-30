"""Check the tiled regularizer against the original eight-time projection and test graph reuse."""

import torch
from torch.utils.checkpoint import checkpoint
from memory import BoundedSIG, SerialGraphs, SIGReg


def reference(reg, z, generator):
    initial = generator.get_state()

    def f(x):
        g = torch.Generator(device=x.device)
        g.set_state(initial)
        return SIGReg.forward(reg, x, g)

    torch.randn(z.size(-1), reg.num_proj, device=z.device, dtype=z.dtype, generator=generator)
    return sum(len(q) * checkpoint(f, q, use_reentrant=False) for q in z.split(8)) / len(z)


def check_sig(device, length, batch):
    reg = BoundedSIG(17, 1024).to(device)
    z = torch.randn(length, batch, 192, device=device, requires_grad=True)

    def run(fn):
        g = torch.Generator(device=device).manual_seed(49317)
        v = fn(reg, z, g)
        (grad,) = torch.autograd.grad(0.015 * v, z)
        return v.detach(), grad, g.get_state()

    base = run(reference)
    opt = run(BoundedSIG.forward)
    for actual, expect in zip(opt, base, strict=True):
        torch.testing.assert_close(actual, expect, rtol=0, atol=0)
    print("Exact SIGReg value, gradient and stream", device, length, batch)


def check_graphs():
    arena = SerialGraphs("cuda")
    net = torch.nn.Sequential(
        torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 64)
    ).cuda()
    params = tuple(net.parameters())

    def compute(x):
        y = net(x)
        return (y, *torch.autograd.grad(y.square().mean(), (x, *params)))

    buffers = {k: torch.randn(16, k, 64, device="cuda", requires_grad=True) for k in (64, 128)}
    snapshots = []
    for k in (128, 128, 64, 64, 128, 64, 128, 64, 128):
        x = buffers[k]
        if k not in arena.graphs:
            arena.capture(k, lambda: compute(x), lambda: net.zero_grad(set_to_none=True))
        with torch.no_grad():
            x.normal_()
            for p in params:
                p.mul_(0.9999)
        snapshots.append((arena.replay(k), tuple(t.detach() for t in compute(x))))
    for outputs, refs in snapshots:
        for value, expected in zip(outputs, refs, strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    with torch.cuda.stream(torch.cuda.Stream()):
        try:
            arena.replay(128)
        except RuntimeError as e:
            assert "owner stream" in str(e)
        else:
            raise AssertionError("foreign stream allowed")
    print("Exact replay with live parameters and fixed outputs, foreign stream rejected")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(3072)
    check_sig("cpu", 9, 24)
    if torch.cuda.is_available():
        for n in (65, 129):
            check_sig("cuda", n, 384)
        check_graphs()
