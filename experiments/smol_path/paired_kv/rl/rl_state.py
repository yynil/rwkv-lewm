"""Transactional checkpoints. Recover the native policy from the FP32 master copy."""

import fcntl
import os
import torch
from rl_policy import PASSES, SAVE


def fingerprint(state, digest):
    weights = dict(state["master"])
    weights.update({f"value/{k}": t for k, t in state["value"].items()})
    for i, slot in state["optimizer"]["state"].items():
        for key, t in slot.items():
            weights[f"adam/{i}/{key}"] = t.reshape(-1)
    for i, t in enumerate(state["rng"]):
        weights[f"rng/{i}"] = t
    return digest(weights)


def read(path, spec, learner, tr):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert state["spec"] == spec
    j = state["step"]
    assert j in SAVE and [r["step"] for r in state["rows"]] == list(range(1, j + 1))
    assert list(state["master"]) == list(learner.master)
    assert all(
        v.dtype == torch.float32 and v.shape == learner.params[k].shape
        for k, v in state["master"].items()
    )
    opt = state["optimizer"]
    expected = learner.opt.state_dict()["param_groups"]
    assert opt["param_groups"] == expected
    flat = [idx for g in expected for idx in g["params"]]
    assert set(opt["state"]) == set(flat)
    for slot in opt["state"].values():
        assert set(slot) == {"step", "exp_avg", "exp_avg_sq"} and slot["step"].item() == j * PASSES
    assert fingerprint(state, tr.digest) == state["fingerprint"]
    assert (
        tr.digest({k: t.to(learner.params[k].dtype) for k, t in state["master"].items()})
        == state["sha"]
    )
    return state


@torch.no_grad()
def restore(path, spec, learner, tr):
    state = read(path, spec, learner, tr)
    for k, t in learner.master.items():
        t.copy_(state["master"][k])
    if learner.value is not None:
        learner.value.load_state_dict(state["value"], strict=True)
    else:
        assert not state["value"]
    learner.opt.load_state_dict(state["optimizer"])
    learner.sync()
    torch.set_rng_state(state["rng"][0])
    torch.cuda.set_rng_state(state["rng"][1])
    assert tr.digest(tr.saved_state(learner.net)) == state["sha"]
    assert fingerprint(snapshot(learner), tr.digest) == state["fingerprint"]
    return state["rows"], state["sha"]


def snapshot(learner):
    return dict(
        master={k: t.detach() for k, t in learner.master.items()},
        value={} if learner.value is None else learner.value.state_dict(),
        optimizer=learner.opt.state_dict(),
        rng=[torch.get_rng_state(), torch.cuda.get_rng_state()],
    )


def save(path, spec, rows, learner, tr, atomic, stop):
    state = snapshot(learner)
    state.update(
        step=len(rows),
        spec=spec,
        rows=rows,
        sha=tr.digest(tr.saved_state(learner.net)),
        fingerprint=fingerprint(state, tr.digest),
    )
    pending = path.with_suffix(".pending")
    # Serialize large writes across workers. The previous checkpoint remains usable.
    with (path.parent.parent / "save.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stop()
        atomic(pending, state, True)
        check = read(pending, spec, learner, tr)
        assert all(check[k] == state[k] for k in ("rows", "sha", "fingerprint"))
        del check
        stop()
        os.replace(pending, path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return state["sha"]
