"""Disposable acceptance. The GPU path runs only inside the idle-device handoff."""

import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import intact_models as base
import numpy as np
import torch
from checks import test_data
from episodes import BATCH, batch, layout, order
from intact_models import (
    HORIZON,
    SIG_SEED,
    SIG_WEIGHT,
    aligned,
    previous,
)
from arms_abc import ROOT, ARMS, Three, Update
from test_sequence import test_sequence
from pair import writejson
from push_data import RUN as OLD
from push_data import Push
from regularize import PackedBridge, SIGReg
from train_episodes import reconcile


def check_layout(ds):
    summary = test_data(ds)
    old = json.loads((OLD / "config.json").read_text())["windows"]
    assert old == ds.info
    for split in ("train", "val"):
        ids = ds.episodes[split]
        for j in range(0, len(ids), BATCH):
            seq, c, f, s = layout(ds, ids[j : j + BATCH])
            i = aligned(c, "cpu").numpy()
            assert np.array_equal(ds.ids[s], ds.ids[f[i]])
            expected = np.minimum((ds.remain[s] - 1) // 5, HORIZON)
            assert np.array_equal(f[i], s + 5 * expected)
            assert np.isfinite(ds.raw[s[:, None] + np.arange(5)]).all()
            last = previous(torch.tensor(s)[:, None], c[1:], torch.tensor([-1])).flatten().numpy()
            assert np.array_equal(last, np.where(ds.steps[s] == 0, -1, s - 5))
    return summary


def active_loss():
    # Force a nonzero penalty. Real short batches can have zero shortfall.
    torch.manual_seed(29)
    x = (torch.randn(512, 192) * 0.001).requires_grad_()
    z = torch.randn_like(x, requires_grad=True)
    reg = PackedBridge(SIGReg(17, 1024))
    reg.output_weight = SIG_WEIGHT
    sig, info = reg.evaluate(x, z, (128,) * 4, torch.Generator().manual_seed(SIG_SEED))
    penalty = info["rvp_loss"]
    raw = info["spectral_penalty"]
    assert raw > 0
    torch.testing.assert_close(penalty.detach(), raw * 0.01)
    grad = torch.autograd.grad(penalty, x)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    # Exercise the actual training objective, including the final addition and VJP.
    actor = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    actor[0].weight.data.fill_(0.5)
    step = SimpleNamespace(
        variant="C",
        world=[],
        actor=list(actor.parameters()),
        src=x,
        y=z,
        bridge=reg,
        h=x,
        z=z,
        counts=(128,) * 4,
        stream=torch.Generator().manual_seed(SIG_SEED),
        mse=x.new_tensor(0.125),
        intent=actor(torch.ones(1, 1)).sum(),
        m=SimpleNamespace(context=actor),
        stats={},
        check=True,
    )
    Update.penalty(step)
    torch.testing.assert_close(actor[0].weight.grad, torch.ones(1, 1))
    torch.testing.assert_close(x.grad, grad)
    torch.testing.assert_close(step.stats["loss"], 0.625 + SIG_WEIGHT * sig.detach() + 0.01 * raw)
    return dict(
        raw=raw.item(),
        weighted=penalty.item(),
        ratio=(penalty / raw).item(),
        h_grad=grad.norm().item(),
    )


def fingerprint(p):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k, v in x.items():
                visit(k)
                visit(v)
        elif isinstance(x, (tuple, list)):
            for i in x:
                visit(i)
        else:
            h.update(repr(x).encode())

    for m in p.models + p.opts:
        visit(m.state_dict())
    visit(p.rng())
    visit([s.get_state() for s in p.stream])
    return h.hexdigest()


def check_math(rows):
    for arm, k in rows.items():
        value = k["pred"] + SIG_WEIGHT * k["sig"] + k["action_loss"]
        if arm != "A":
            assert np.isclose(
                k["action_loss"], 0.1 * k["local_nll"] + 0.05 * k["goal_nll"], atol=1e-6
            )
        assert (k["intent_to_world"] > 0) == (arm == "B")
        assert k["sadl_raw"] >= 0
        value += 0.01 * k["sadl_raw"]
        assert np.isclose(k["loss"], value, atol=1e-6, rtol=1e-6)
        assert (
            (k["actor_grad"] > 0) == (arm != "A") and k["target_grad"] > 0 and k["encoder_grad"] > 0
        )
    assert tuple(rows) == ARMS


def test_replay(device):
    torch.set_num_threads(1)
    if device == "cpu":
        assert not torch.cuda.is_available()
    else:
        assert torch.cuda.get_device_capability() == (8, 6)
        assert "3090 Ti" in torch.cuda.get_device_name()
        import stateful

        stateful.library()
    ds = Push()
    report = {"device": device, "data": check_layout(ds), "nonzero_sadl": active_loss()}
    print(report)
    report["sequence"] = test_sequence(device)
    p = Three(ds, device)
    report["parameters"] = p.spec["parameters"]
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        for model in p.models:
            for layer in model.dynamics.layers:
                if hasattr(layer, "att"):
                    assert layer.forward.__globals__["scan"] is stateful.scan
    ids = order(ds, 1)
    first, second = (
        ([16766, 202], [1717, 16766]) if device == "cpu" else (ids[:BATCH], ids[BATCH : 2 * BATCH])
    )
    for sub in [first, second]:
        assert set(sub) <= set(ids)
    report["ids"] = [list(map(int, i)) for i in (first, second)]
    with ExitStack() as stack:
        if device == "cpu":
            # Force chunked activation checkpointing on tiny real-image inputs.
            stack.enter_context(patch.object(base, "MICRO", 12))
            dummy = torch.Generator().manual_seed(0)
            stack.enter_context(patch("torch.cuda.get_rng_state", dummy.get_state))
            stack.enter_context(patch("torch.cuda.set_rng_state", dummy.set_state))
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp")))
        path = tmp / "last.pt"
        cursor = dict(step=1, epoch=1, next_batch=1)
        a = p.step(batch(ds, first), True, True)
        check_math(a)
        p.save(path, cursor)
        print("first", [(k, v["pred"]) for k, v in a.items()])
        data = batch(ds, second)
        b = p.step(data, True)
        check_math(b)
        for arm, row in b.items():
            assert (row["intent_context"] > 0) == (arm != "A")
            assert row["boundary_grad"] > 0
            assert row["decay_grad"] > 0
            assert row["qkv_grad"] > 0
        print("second", {a: b[a]["boundary_grad"] for a in ARMS})
        digest = fingerprint(p)
        path.with_suffix(".pt.tmp").write_bytes(b"interrupted")
        log = tmp / "train.jsonl"
        log.write_bytes(b'{"step":1}\n{"step":2}\n{')
        assert p.restore(path) == cursor
        reconcile(log, 1)
        assert log.read_bytes() == b'{"step":1}\n'
        c = p.step(data, True)
        assert all(b[k]["loss"] == c[k]["loss"] for k in ARMS)
        assert digest == fingerprint(p)
        report.update(first=a, second=b, replayed_sha256=digest, transitions=len(data.actions))
    if device == "cuda":
        import hybrid_eval as ev

        tasks = ev.cases(ds)[:2]
        shared = None
        for i, m in enumerate(p.models):
            for controller in ["direct", "cem"] if i else ["cem"]:
                row = ev.control(
                    m.eval(), "carry", ds, tasks, controller, 4001, ns=8, iters=2, elite=2, turns=2
                )
                if controller == "cem":
                    if shared is not None:
                        assert shared == row["noise"]
                    shared = row["noise"]
        report["cem_noise"] = shared
    report["code"] = p.spec["code"]
    return report


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    writejson(ROOT / "results/cpu.json", test_replay("cpu"))
    print("CPU passed")
