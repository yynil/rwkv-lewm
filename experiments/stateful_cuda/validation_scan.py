"""Validate the opt-in operator against phase2.scan and the cached original x070 CUDA op."""

import json
import os
from pathlib import Path

import dynamics
import stateful
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
NAMES = ("y", "state", "dr", "dw", "dk", "dv", "da", "db", "ds0")


def write(path, result):
    p = ROOT / "results" / path
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    os.replace(tmp, p)


def sample(B, T, H=3, seed=321):
    rng = torch.Generator().manual_seed(seed + T)

    def rand():
        return torch.randn(B, T, H, 64, generator=rng)

    kk = F.normalize(rand(), dim=-1)
    a = rand().sigmoid()
    vectors = [rand() * 0.2, rand() - 2.5, rand() * 0.14, rand() * 0.23, -kk, kk * a]
    s = torch.randn(B, H, 64, 64, generator=rng) * 0.07
    return (
        [x.flatten(2).bfloat16() for x in vectors],
        s,
        rand().flatten(2) * 0.26,
        torch.randn(s.shape, generator=rng) * 0.08,
    )


def fresh(sample, dev="cuda"):
    vec, s, dy, ds = sample
    return [x.to(dev).detach().requires_grad_() for x in [*vec, s]], dy.to(dev), ds.to(dev)


def run(op, inputs, dy, ds, parts=None, detach=False, lengths=None, only="both"):
    x, s = inputs[:-1], inputs[-1]
    t0 = 0
    ys = []
    for length in parts or [x[0].shape[1]]:
        options = {} if lengths is None else {"lengths": (lengths - t0).clamp(0, length)}
        y, s = op(
            *(v[:, t0 : t0 + length] for v in x), s.detach() if t0 and detach else s, **options
        )
        ys.append(y)
        t0 += length
    assert t0 == x[0].shape[1]
    y = torch.cat(ys, 1) if len(ys) > 1 else ys[0]
    pairs = [(y, dy), (s, ds)]
    if only == "state":
        pairs = pairs[1:]
    if only == "y":
        pairs = pairs[:1]
    if only == "suffix":
        pairs = [(ys[-1], dy[:, -ys[-1].shape[1] :])]
    outputs, seeds = zip(*pairs)
    g = torch.autograd.grad(outputs, inputs, seeds, allow_unused=True)
    return [p.detach() for p in (y, s)] + [
        torch.zeros_like(v) if t is None else t for v, t in zip(inputs, g)
    ]


def errors(actual, expected, exact=False):
    assert len(actual) == len(expected)
    out = {}
    for name, x, y in zip(NAMES, actual, expected):
        assert x.shape == y.shape and x.dtype == y.dtype
        x, y = x.float().cpu(), y.float().cpu()
        diff = x - y
        rel = float(diff.norm() / y.norm().clamp_min(1.0e-12))
        peak = float(diff.abs().max())
        ok = (
            peak == 0
            if exact
            else (
                (rel <= 3e-5 and peak <= 2e-5)
                if name in ("y", "state", "ds0")
                else (rel <= 0.002 and peak <= 0.012)
            )
        )
        assert ok and torch.isfinite(x).all(), (name, rel, peak)
        out[name] = dict(relative_l2=rel, max_abs=peak)
    return out


def ragged(r, w, k, v, a, b, s, lengths):
    # Independent reference. No state update or gradient through padding.
    x = (r, w, k, v, a, b)
    seq = []
    for t in range(r.shape[1]):
        y, next_s = dynamics.scan(*(p[:, t : t + 1] for p in x), s)
        valid = lengths > t
        s = torch.where(valid[:, None, None, None], next_s, s)
        seq.append(y * valid[:, None, None])
    return torch.cat(seq, 1), s


def case(T):
    args, dy, ds = fresh(sample(4, T))
    saved = args[-1].detach().clone()
    ref = run(dynamics.scan, args, dy, ds)
    fused = run(stateful.scan, args, dy, ds)
    result = {"ref": errors(fused, ref)}
    if T > 1:
        parts = [3, 5, T - 8] if T > 8 else [1, T - 1]
        split = run(stateful.scan, args, dy, ds, parts)
        result["split"] = errors(split, fused, exact=True)
    assert torch.equal(saved, args[-1])
    return result


def special():
    inputs, dy, ds = fresh(sample(5, 13))
    report = {}
    lens = torch.tensor([0, 1, 4, 9, 13], dtype=torch.int32, device="cuda")
    ref = run(ragged, inputs, dy, ds, lengths=lens)
    fused = run(stateful.scan, inputs, dy, ds, lengths=lens)
    report["variable_lengths"] = errors(fused, ref)
    mixed = run(stateful.scan, inputs, dy, ds, [5, 8], lengths=lens)
    errors(mixed, fused, exact=True)
    assert torch.equal(fused[1][0], inputs[-1][0]) and torch.equal(fused[-1][0], ds[0])
    mask = torch.arange(13, device="cuda")[None, :] >= lens[:, None]
    altered = [
        q.detach().masked_fill(mask[..., None], 37).requires_grad_() for q in inputs[:-1]
    ] + [inputs[-1]]
    padded = run(stateful.scan, altered, dy, ds, lengths=lens)
    errors(padded, fused, exact=True)
    assert all(not q[mask].count_nonzero().item() for q in [fused[0], *fused[2:8]])
    for only in ["y", "state", "suffix"]:
        ref = run(dynamics.scan, inputs, dy, ds, [5, 8], only=only)
        got = run(stateful.scan, inputs, dy, ds, [5, 8], only=only)
        report[only] = errors(got, ref)
    cut = run(stateful.scan, inputs, dy, ds, [5, 8], only="suffix", detach=True)
    report["prefix_grad"] = float(got[5][:, :5].float().norm())
    report["truncated_grad"] = float(cut[5][:, :5].float().norm())
    assert report["prefix_grad"] > 0 and report["truncated_grad"] == 0
    assert torch.equal(cut[0], got[0])
    report["padding_invariant"] = True
    return report


def official():
    # Upstream op assumes stream zero, zero initial state, no terminal cotangent, T multiple of 16.
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    library = ROOT.parent / "build/rwkv7_clampw/rwkv7_clampw.so"
    torch.ops.load_library(str(library))
    x, dy, ds = fresh(sample(4, 16))
    x = x[:-1]
    vec = [v.detach().view(4, 16, 3, 64) for v in x]
    dy = dy.bfloat16()
    y = torch.empty_like(vec[0])
    cp = torch.empty(4, 3, 1, 64, 64, device="cuda")
    aux = torch.empty_like(y, dtype=torch.float32)
    g = [torch.empty_like(v) for v in vec]
    torch.ops.rwkv7_clampw.forward(*vec, y, cp, aux)
    torch.ops.rwkv7_clampw.backward(*vec, dy.view_as(y), cp, aux, *g)
    z, st = stateful.scan(*x)
    gz = torch.autograd.grad(z, x, dy.float())
    a = [z.detach().bfloat16(), st.detach(), *gz]
    b = [y.flatten(2), cp[:, :, 0].transpose(2, 3), *[q.flatten(2) for q in g]]
    # The native path rounds y to BF16.
    return {
        "state_max_abs": float((a[1] - b[1]).abs().max()),
        "native_bf16": {
            k: float((p.float() - q.float()).norm() / q.float().norm())
            for k, p, q in zip(NAMES, a, b)
        },
    }


def double_reference(r, w, k, v, a, b, s):
    # Independent, unbatched-in-time FP64 CPU reference for the long test.
    vec = [q.double().unflatten(-1, (-1, 64)) for q in (r, w, k, v, a, b)]
    s = s.double()
    ys = []
    for t in range(r.shape[1]):
        rt, wt, kt, vt, at, bt = (x[:, t] for x in vec)
        projected = torch.einsum("bhij,bhj->bhi", s, at)
        s = s * torch.exp(-0.6065306597 * wt.sigmoid()).unsqueeze(-2)
        s = s + projected.unsqueeze(-1) * bt.unsqueeze(-2) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        ys.append(torch.einsum("bhij,bhj->bhi", s, rt).flatten(1))
    return torch.stack(ys, 1).float(), s.float()


def long_reference():
    raw = sample(2, 128)
    return raw, run(double_reference, *fresh(raw, "cpu"))


def long_case(raw, ref):
    # All copies, forward and backward on a non-default PyTorch stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        args, dy, ds = fresh(raw)
        full = run(stateful.scan, args, dy, ds)
        split = run(stateful.scan, args, dy, ds, [1, 3, 24, 26, 17, 31, 26])
        return dict(fp64=errors(full, ref), split=errors(split, full, exact=True))


def test_all():
    d = {str(t): case(t) for t in [1, 3, 8, 16, 25, 32, 64]}
    d["long"] = long_case(*long_reference())
    d["special"] = special()
    d["official"] = official()
    assert max(d["official"]["native_bf16"].values()) < 0.002
    write("validation.json", d)
    return d


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    print(test_all()["special"]["prefix_grad"])
