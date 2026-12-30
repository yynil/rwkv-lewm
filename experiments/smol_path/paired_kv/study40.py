"""Continue a completed PushT fit without resetting its data stream or AdamW."""

import hashlib
import math
import time

import torch

from study20 import JOBS, TOTAL as START, check_state, cursors, evaluate, restore

END = 40_000
RAMP = 500
PEAK = 2e-5
FLOOR = 2.5e-6
MILESTONES = (25_000, 30_000, 35_000, END)
NEW_START = 73_000


def rate(config, i, total):
    """The first continuation update has zero-based index 20000."""
    if total != END or not START <= i < END:
        raise ValueError("Outside continuation")
    k = i + 1 - START
    if k <= RAMP:
        return FLOOR + (PEAK - FLOOR) * k / RAMP
    t = (k - RAMP) / (END - START - RAMP)
    return FLOOR + (PEAK - FLOOR) * (1.0 + math.cos(math.pi * t)) / 2


def order_digest(order):
    return hashlib.sha256(order.contiguous().numpy().tobytes()).hexdigest()


def specification(parent, spec, order, q):
    old = q.read(parent / "spec.json")
    assert old == dict(spec, code=old["code"], order=order_digest(order[:START]))
    assert old["steps"] == START and old["frozen_vision"] and old["frozen_world"]
    assert (parent / "last.pt").samefile(parent / "step-20000.pt")
    assert not (parent / "last.pt").is_symlink()
    done = q.read(parent / "complete.json")
    trial = q.read(parent / "eval-20000.json")
    assert done["spec"] == trial["spec"] == old and done["step"] == trial["step"] == START
    assert done["sha"] == trial["sha"] and done["scores"]["20000"] == trial["summary"]
    return dict(
        spec,
        order=order_digest(order),
        parent_order=old["order"],
        parent_sha=done["sha"],
        parent_stream=done["stream"],
        parent_code=old["code"],
        start=START,
        steps=END,
        lr=PEAK,
        warmup=RAMP,
        decay=END - START - RAMP,
        eval_steps=list(MILESTONES),
        new_starts=[NEW_START, NEW_START + 99],
        new_seed=NEW_START,
        new_steps=[START, END],
    )


def optimizer_digest(state, tr):
    assert len(state["state"]) == 155
    assert all(set(g) == {"step", "exp_avg", "exp_avg_sq"} for g in state["state"].values())
    return tr.digest(
        {f"{i}/{key}": t.reshape(-1) for i, g in state["state"].items() for key, t in g.items()}
    )


def reload_checked(ck, net, opt, tr):
    assert list(ck["model"]) == list(net.parameters_for_sft())
    expected = optimizer_digest(ck["opt"], tr)
    restore(ck, net, opt, tr)
    assert opt.state_dict()["param_groups"] == ck["opt"]["param_groups"]
    assert optimizer_digest(opt.state_dict(), tr) == expected
    assert all(torch.equal(a, b) for a, b in zip(cursors(), ck["rng"], strict=True))
    return expected


def replay(parent, folder, spec, q, tr, net, opt, update):
    """Run update 20001 twice from the durable source and rewind before training."""
    old = q.read(parent / "spec.json")

    def rewind():
        ck = torch.load(parent / "last.pt", weights_only=True, map_location="cpu")
        check_state(ck, old, tr.digest)
        assert ck["step"] == START and ck["sha"] == spec["parent_sha"]
        assert ck["stream"] == spec["parent_stream"]
        assert ck["rows"] == q.read(parent / "curve.json")
        assert ck["opt"]["param_groups"][0]["lr"] == ck["rows"][-1]["lr"]
        moments = reload_checked(ck, net, opt, tr)
        return ck["rows"], moments

    def probe():
        _, moments = rewind()
        values = update(START)
        return dict(
            replayed=True,
            step=START + 1,
            initial=spec["parent_sha"],
            moments=moments,
            model=tr.digest(tr.saved_state(net)),
            optimizer=optimizer_digest(opt.state_dict(), tr),
            draws=tr.digest({str(i): t for i, t in enumerate((*values, *cursors()))}),
        )

    first = probe()
    assert probe() == first
    rows, moments = rewind()
    assert moments == first["moments"]
    opt.zero_grad(set_to_none=True)
    q.tower.atomic(folder / "restart.json", first)
    print(folder.name, "verified parent, moments, RNG and replay of update 20001", flush=True)
    return START, spec["parent_sha"], rows, spec["parent_stream"]


def check_anchor(q, directory, step, anchor, prefix="eval"):
    trial = q.read(directory / f"{prefix}-{step:05}.json")
    assert len(trial["blocks"]) == len(anchor["blocks"]) == 10
    for a, b in zip(trial["blocks"], anchor["blocks"], strict=True):
        assert a["start_sha"] == b["start_sha"] and a["first_noise_sha"] == b["first_noise_sha"]


def generalization(parent, folder, spec, q, tr, net, actor, sha, stop, status, validate):
    """Open the reserved set only when all four fixed-start fits have finished."""
    anchor = q.read(parent / "eval-20000.json")
    for step in MILESTONES:
        check_anchor(q, folder, step, anchor)
    status("wait_fixed", END, 100)
    ready = [folder.parent / f"{name}-{seed}" / "eval-40000.json" for name, seed in JOBS]
    while not all(f.is_file() for f in ready):
        stop()
        time.sleep(3)
    for f in ready:
        fixed = q.read(f)
        validate(fixed["rows"])
        assert fixed["spec"]["code"] == spec["code"] and fixed["step"] == END
        check_anchor(q, f.parent, END, anchor)

    results = {}
    with torch.no_grad():
        params = net.parameters_for_sft()
        for step, directory, expected in [(START, parent, spec["parent_sha"]), (END, folder, sha)]:
            stop()
            ck = torch.load(directory / "last.pt", weights_only=True, map_location="cpu", mmap=True)
            check_state(ck, q.read(directory / "spec.json"), tr.digest)
            assert ck["sha"] == expected and ck["step"] == step
            for key, p in params.items():
                p.copy_(ck["model"][key])
            del ck
            assert tr.digest(tr.saved_state(net)) == expected
            phase = f"new_{step}"
            status(phase, END, 0)
            evaluate(
                q,
                actor,
                net,
                folder,
                spec,
                step,
                expected,
                stop,
                lambda _p, _s, n: status(phase, END, n),
                validate,
                held=True,
            )
            results[str(step)] = q.read(folder / f"new-{step:05}.json")["summary"]
    check_anchor(q, folder, END, q.read(folder / "new-20000.json"), prefix="new")
    assert tr.digest(tr.saved_state(net)) == sha
    return results
