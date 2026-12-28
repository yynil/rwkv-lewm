"""Verify an actual reset, not a detach, before short-context training."""

import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from length_models import Three, BudgetTape, previous, ROOT
from accept_three import check_math, fingerprint
from episodes import Batch, edges
import intact_models
from pair import writejson
from windows import digest


def boundary(m, cap, dev):
    m.eval()
    # Closed AdaLN gates at initialization would make a reset test vacuous.
    for layer in m.dynamics.layers:
        mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
        with torch.no_grad():
            mod[-1].weight.normal_(0, 0.01)
            mod[-1].bias.fill_(0.2)
    n = cap + 3
    z = torch.randn(n, 192, device=dev, requires_grad=True)
    u = torch.randn(n, 10, device=dev, requires_grad=True)
    counts = (1,) * (n + 1)
    tape = BudgetTape(m, z, u, counts, False, cap=cap)
    for t, sizes in edges(counts):
        tape.forward(t, sizes)
    y = tape.readout()
    with torch.no_grad():
        from recurrence import advance

        expected = advance(m, z[cap:], u[cap:], (1, 1, 1), None)[0]
        torch.testing.assert_close(y[cap:], expected, rtol=0, atol=0)
        seq = previous(y, counts[1:], torch.zeros(1, 192, device=dev), cap=cap)
        assert not seq[cap].count_nonzero() and torch.equal(seq[cap + 1], y[cap])
    g = torch.zeros_like(y)
    g[-1] = torch.randn_like(g[-1])
    while tape.history:
        tape.reverse(g)
    assert z.grad[:cap].count_nonzero() == 0 and u.grad[:cap].count_nonzero() == 0
    assert z.grad[cap].norm() > 0 and u.grad[cap].norm() > 0
    return float(z.grad[cap].norm())


def data(j, dev):
    info = json.loads((ROOT / "results/fixture.json").read_text())
    path = ROOT / f"results/batch{j}.npz"
    assert digest(np.fromfile(path, np.uint8)) == info["sha"][j]
    with np.load(path) as f:
        count = tuple(map(int, f["counts"]))
        w = 128 if dev == "cuda" else 2
        ids = f["ids"][:w]
        # CPU test uses 19 steps of two actual training trajectories.
        sizes = tuple(min(w, n) for n in count[: None if dev == "cuda" else 20])

        def pick(x, s):
            offsets = np.cumsum((0,) + s)
            return torch.from_numpy(
                np.concatenate([x[i : i + n] for i, n in zip(offsets, sizes[: len(s)])])
            )

        if dev == "cpu":
            pix = pick(f["pixels"], count)
            starts = np.arange(19) * 128
            original = f["actions"]
            act = torch.from_numpy(np.concatenate([original[i : i + w] for i in starts]))
        else:
            pix, act = torch.from_numpy(f["pixels"]), torch.from_numpy(f["actions"])
        return Batch(ids, sizes, pix, act)


def run(dev, cap):
    torch.set_num_threads(1)
    if dev == "cpu":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    else:
        assert torch.cuda.get_device_capability() in [(8, 6), (8, 9)]
    d = SimpleNamespace(info=json.loads((ROOT / "results/fixture.json").read_text())["data"])
    p = Three(d, dev, cap)
    with ExitStack() as stack:
        if dev == "cpu":
            stack.enter_context(patch.object(intact_models, "MICRO", 12))
            dummy = torch.Generator().manual_seed(0)
            stack.enter_context(patch("torch.cuda.get_rng_state", dummy.get_state))
            stack.enter_context(patch("torch.cuda.set_rng_state", dummy.set_state))
        else:
            import stateful

            for m in p.models[1:]:
                for layer in m.dynamics.layers:
                    if hasattr(layer, "att"):
                        assert layer.forward.__globals__["scan"] is stateful.scan
        path = (
            Path(stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT / "results"))) / "last.pt"
        )
        a = p.step(data(0, dev), True, True)
        check_math(a)
        p.save(path, dict(step=1))
        x = data(1, dev)
        b = p.step(x, True)
        check_math(b)
        for row in b.values():
            assert (row["boundary_grad"] > 0) == (cap == 16)
        sha = fingerprint(p)
        assert p.restore(path) == dict(step=1)
        c = p.step(x, True)
        assert all(b[k]["loss"] == c[k]["loss"] for k in b) and sha == fingerprint(p)
        tests = {arm: boundary(m, cap, dev) for arm, m in zip(b, p.models, strict=True)}
        result = dict(
            spec=p.spec,
            first=a,
            second=b,
            reset=tests,
            replay=sha,
            rows=len(x.ids),
            transitions=len(x.actions),
        )
        writejson(ROOT / f"results/{dev}-{cap}.json", result)
        print(cap, dev, "replay", sha, "reset", tests, flush=True)
        return result


if __name__ == "__main__":
    import sys

    for cap in (8, 16):
        run(sys.argv[1], cap)
