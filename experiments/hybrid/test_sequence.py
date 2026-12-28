"""Exercise the real state tree with nonzero gates and no dropout."""

import torch
from dynamics import branch
from episodes import compact, edges, pack
from hybrid_models import ARMS, Model, ROOT
from pair import writejson
from recurrence import Tape, direct
from sequence import WINDOW, attend


def verify(m):
    m.eval()
    dyn = m.dynamics
    device = next(m.parameters()).device
    with torch.no_grad():
        for layer in dyn.layers:
            mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
            mod[-1].weight.normal_(0, 0.01)
            mod[-1].bias.fill_(0.25)
    sizes = (3,) * 4 + (2,) * 6 + (1,) * 7
    counts = (3,) + sizes
    z = torch.randn(sum(sizes), 192, device=device, requires_grad=True)
    a = torch.randn(sum(sizes), 10, device=device, requires_grad=True)
    # Only terminal prediction from the longest trajectory drives the gradient.
    seed = torch.randn_like(z[-1])
    tape = Tape(m, z, a, counts, False)
    for t, sub in edges(counts):
        tape.forward(t, sub)
    y = tape.readout()
    (y[-1] @ seed).backward()
    while tape.history:
        tape.reverse(y.grad)
    assert len(tape.links) == 2 and min(tape.links) > 0
    assert z.grad[0].norm() > 0 and a.grad[0].norm() > 0
    assert not z.grad[1:3].count_nonzero() and not a.grad[1:3].count_nonzero()
    params = [p for p in dyn.parameters() if p.grad is not None]
    expected = [q.grad.detach().clone() for q in (z, a, *params)]
    plain = direct(m, z, a, counts, False, fill=9.0)
    grads = torch.autograd.grad(plain[-1] @ seed, (z, a, *params))
    torch.testing.assert_close(plain, y, rtol=0, atol=0)
    for g, ref in zip(grads, expected):
        torch.testing.assert_close(g, ref, rtol=1.0e-4, atol=1.0e-5)
    with torch.no_grad():
        x, u = pack(z, sizes), pack(m.action_encoder(a), sizes)
        whole, end = dyn(x, None, u)
        assert len(end) == 8
        for kind, cache in zip(dyn.layout, end):
            if kind == "R":
                assert len(cache) == 3 and cache[0].shape == (3, 3, 64, 64)
            else:
                assert len(cache) == 2
                assert cache[0].shape == (3, 16, WINDOW - 1 if kind == "L" else 17, 64)
        atol = 0.035 if x.is_cuda else 0.003
        torch.testing.assert_close(compact(whole, sizes), y, atol=atol, rtol=0.01)
        state, steps = None, []
        for t in range(len(sizes)):
            single, state = dyn.step(x[:, t], state, u[:, t])
            steps.append(single)
        diff = compact(torch.stack(steps, 1) - whole, sizes)
        single_err = diff.abs().max()
        assert single_err < atol, single_err
        changed = x.clone()
        changed[:, 8:] += torch.randn_like(changed[:, 8:])
        torch.testing.assert_close(dyn(changed, None, u)[0][:, :8], whole[:, :8], atol=0, rtol=0)
        forked = branch(state, 2)
        test = dyn(x[:, :1].repeat_interleave(2, 0), forked, u[:, :1].repeat_interleave(2, 0))[0]
        torch.testing.assert_close(test[::2], test[1::2])
        torch.testing.assert_close(dyn(x, None, u)[0], whole, atol=0, rtol=0)
        if "L" in dyn.layout:
            block = dyn.layers[3]
            left, _ = attend(block, x, u, None, True)
            tail, _ = attend(block, x[:, -WINDOW:], u[:, -WINDOW:], None, True)
            torch.testing.assert_close(left[:, -1], tail[:, -1], atol=atol, rtol=0.01)
            full, _ = attend(block, x, u, None, False)
            assert (left[:, -1] - full[:, -1]).abs().max() > 0.002
    return dict(
        layout=dyn.layout,
        first_z_grad=z.grad[0].norm().item(),
        first_action_grad=a.grad[0].norm().item(),
        single_max=single_err.item(),
        boundary_norms=[v.item() for v in tape.links],
        parameter_grads=len(params),
    )


def test_sequence(device="cpu"):
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        report = {}
        for arm in ARMS:
            report[arm] = verify(Model(arm, device))
            print(arm, report[arm])
        return report


if __name__ == "__main__":
    assert not torch.cuda.is_available()
    writejson(ROOT / "results/sequence.json", test_sequence())
