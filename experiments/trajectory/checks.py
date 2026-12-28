"""CPU-only reference with actual six-layer x070 code and native PyTorch recurrence."""

from pathlib import Path
import copy
from unittest.mock import patch
import torch
import numpy as np
import torch.utils.cpp_extension
from arms import PushModel
from pair import writejson, SEED, SIG_SEED
from validation_model import cached_op
from episodes import order, batch, layout, antecedents, edges, BATCH
from regularize import SIGReg, PackedBridge, SIG
from engine import Update, optimizer, pixels
from recurrence import Tape, direct
from push_data import Push, RUN


def test_data(ds):
    v = np.load(RUN / "split.npz")
    for k in ("train", "val"):
        assert np.array_equal(v[k], ds.episodes[k])
    total = 0
    ids = order(ds, 1)
    for i in range(0, len(ids), BATCH):
        sub, counts, f, s = layout(ds, ids[i : i + BATCH])
        assert counts[0] == len(sub)
        total += len(s)
    assert total == int(((ds.lengths[ids] - 1) // 5).sum())
    assert set(ids) == set(v["train"]) and len(ids) == len(set(ids))
    return dict(
        transitions=total, frames=total + len(ids), episodes=len(ids), tail=len(ids) % BATCH
    )


def test_reg():
    sig = SIGReg(knots=17, num_proj=1024)
    r = PackedBridge(sig)
    records = []
    for counts in [(7, 7, 7, 7), (7, 7, 4, 4, 3, 1)]:
        z = torch.randn(sum(counts), 192, requires_grad=True)
        h = torch.randn_like(z, requires_grad=True)

        def rng():
            return torch.Generator().manual_seed(SIG_SEED)

        stream = rng()
        value, stats = r.evaluate(h, z, counts, stream)

        def reference(x):
            return sum(
                n * sig(q.unsqueeze(0), generator=rng()) for n, q in zip(counts, x.split(counts))
            ) / len(x)

        expected = reference(z)
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(
            torch.autograd.grad(value, z)[0],
            torch.autograd.grad(expected, z)[0],
            atol=2e-7,
            rtol=1e-4,
        )
        zero = reference(torch.zeros_like(z))
        torch.testing.assert_close(stats["output_energy_scale"], zero)
        stream2 = rng()
        sig(z[:7].unsqueeze(0), generator=stream2)
        assert torch.equal(stream.get_state(), stream2.get_state())
        records.append(dict(counts=counts, sig=float(value.detach()), zero=float(zero)))
    return records


def test_tape(m):
    counts = tuple(sum(length >= t for length in [21, 17, 16, 12, 9, 8, 3]) for t in range(22))
    n = sum(counts[1:])
    a = torch.randn(n, 10)
    z = torch.randn(n, 192, requires_grad=True)
    dy = torch.zeros_like(z)
    dy[-1] = torch.randn(192)
    m.eval()
    report = {}
    for cut in (False, True):
        m.zero_grad(set_to_none=True)
        z.grad = None
        y = direct(m, z, a, counts, cut)
        y.backward(dy)
        ref = z.grad.clone()
        params = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
        with torch.no_grad():
            alt = direct(m, z, a, counts, cut, fill=9.0)
            torch.testing.assert_close(alt, y, rtol=0, atol=0)
            # Each episode read independently from state=None.
            single = []
            for j in range(counts[0]):
                indices = []
                off = 0
                for k in counts[1:]:
                    if j < k:
                        indices.append(off + j)
                    off += k
                yy = direct(m, z[indices], a[indices], (1,) * (len(indices) + 1), cut)
                single.append((yy - y[indices]).abs().max())
            separate = float(torch.stack(single).max())
            assert separate < 0.04, separate
        m.zero_grad(set_to_none=True)
        z.grad = None
        tape = Tape(m, z, a, counts, cut)
        for t, sizes in edges(counts):
            tape.forward(t, sizes)
        torch.testing.assert_close(tape.readout(), y, rtol=0, atol=0)
        while tape.history:
            tape.reverse(dy)
        torch.testing.assert_close(z.grad, ref, atol=1e-7, rtol=1e-5)
        for name, p in m.named_parameters():
            if name in params:
                torch.testing.assert_close(p.grad, params[name], atol=2e-6, rtol=1e-4)
        first = float(z.grad[: sum(counts[1:9])].norm())
        assert (first == 0) == cut
        report["tb8" if cut else "full"] = dict(
            first8=first,
            max_error=float((ref - z.grad).abs().max()),
            independent_error=separate,
            params=len(params),
        )
    return report


def test_update(model, ds):
    # Native autograd all the way back to real pixels. Real BN, dropout and SIGReg.
    model.train()
    raw = batch(ds, [16793, 10587, 12678, 16848])
    assert set(raw.ids) <= set(ds.episodes["train"])
    results = {}
    for cut in [False, True]:
        ref = copy.deepcopy(model)
        ref.zero_grad(set_to_none=True)
        net = copy.deepcopy(model)
        opt = optimizer(net)
        opt2 = optimizer(ref)

        def rng():
            return torch.Generator().manual_seed(SIG_SEED)

        def bridge():
            return PackedBridge(SIGReg())

        torch.manual_seed(112)
        u = Update(net, opt, bridge(), rng(), raw, cut, 16, True)
        row = u.run()
        end = torch.get_rng_state()
        torch.manual_seed(112)
        h = torch.cat([ref._encoder_forward(pixels(x, "cpu")) for x in raw.pixels.split(16)])
        z = ref.projector(h)
        y = direct(ref, antecedents(z, raw.counts), raw.actions, raw.counts, cut)
        pred = ref.pred_proj(y)
        sig, info = bridge().evaluate(h, z, raw.counts, rng())
        loss = (pred - z[len(raw.ids) :]).square().mean() + SIG * sig + info["rvp_loss"]
        torch.testing.assert_close(u.pred, pred, rtol=0, atol=0)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0, error_if_nonfinite=True)
        opt2.step()
        assert torch.equal(end, torch.get_rng_state())
        assert abs(row["loss"] - float(loss.detach())) < 1e-6
        assert abs(row["grad"] - float(grad)) < 0.0002
        peak = 0
        for k, v in net.state_dict().items():
            target = ref.state_dict()[k]
            if "running_" in k or "num_batches_tracked" in k:
                assert torch.equal(v, target)
            peak = max(peak, float((v - target).abs().max()))
        assert peak < 1.1e-4
        gradients = {}
        for (name, v), other in zip(net.named_parameters(), ref.parameters()):
            if v in opt.state:
                grad1, grad2 = opt.state[v]["exp_avg"], opt2.state[other]["exp_avg"]
                gradients[name] = float((grad1 - grad2).square().sum())
        denom = sum(float(v["exp_avg"].square().sum()) for v in opt2.state.values())
        relative = (sum(gradients.values()) / denom) ** 0.5
        assert relative < 1e-4
        results["tb8" if cut else "full"] = dict(
            **row, max_param_delta=peak, relative_first_moment=relative
        )
    assert results["full"]["loss"] == results["tb8"]["loss"]
    return results


def main():
    assert not torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES empty"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    ds = Push()
    result = dict(data=test_data(ds), regularization=test_reg())
    print(result)
    with patch.object(torch.utils.cpp_extension, "load", cached_op):
        m = PushModel(True)
    with torch.no_grad():
        for layer in m.dynamics.layers:
            layer.mod[-1].bias.view(6, 192)[[2, 5]] = 0.3
    result["state"] = test_tape(m)
    print(result["state"])
    result["paired"] = test_update(m, ds)
    print(result["paired"])
    writejson(Path("results/cpu.json"), result)


if __name__ == "__main__":
    main()
