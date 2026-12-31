"""Isolated B/C replay or D per-draw PPO-clipped flow ratios for one rank."""

from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import rl_policy as rl
import replay
import update
from design import read, sha, verify_credit
from flow_protocol import STAGES, motion
from integrity import measure
from reward import WEIGHTS, score
from traces import save_once


def draw_score(net, v, w, p, action, count, noise, times):
    a, valid = rl.prefix_target(action, count)

    def repeat(x):
        return x.repeat_interleave(rl.DRAWS, dim=0)

    inputs = net.inputs(repeat(v), repeat(w), repeat(p))
    raw = net.flow.forward(*inputs, repeat(a), noise=noise.flatten(0, 1), time=times.flatten())
    err = raw[:, :, :2].reshape(len(v), rl.DRAWS, rl.CHUNK, 2).sum(-1)
    return -0.5 * (err * valid[:, None]).sum(-1)


def draw_objective(base, dlog, adv, mask):
    assert dlog.shape == (len(adv), rl.DRAWS) and mask.shape == adv.shape
    loss, stats = base(dlog, adv[:, None], mask[:, None])
    return loss / rl.DRAWS, stats / rl.DRAWS


@contextmanager
def per_draw():
    before = rl.flow_score, rl.objective
    try:
        rl.flow_score, rl.objective = draw_score, partial(draw_objective, before[1])
        yield
    finally:
        rl.flow_score, rl.objective = before


def apply(cell, demos, learner, j, scale, stop, batch, meta, trace, path):
    assert (rl.HORIZON, rl.EXEC, rl.PASSES, rl.GAE_LAMBDA, rl.DRAWS) == (300, 8, 2, 0.95, 4)
    assert cell in STAGES and learner.flow_ratio and (learner.value is None) == (cell != "D")
    shaped = score(trace, scale)
    safety = measure(trace, shaped)
    moves = motion(trace)
    assert moves["successes"] == safety["converted"] and moves["reach90"] == safety["peak90"]
    raw_hash = sha(path)
    ledger = path.with_suffix(".credit.npz")
    fields = {}
    info = {}
    for k in ("count", "binary"):
        np.testing.assert_array_equal(
            batch["reward" if k == "binary" else k].cpu().numpy(), shaped[k]
        )
    if cell == "D":
        assert learner.value.clock and learner.success_only and demos is None
        prior, fields = update.credit(learner.value, batch, shaped)
        error = verify_credit({**shaped, **fields}, 0.95)
    else:
        assert demos is not None
        seed = learner.seed
        method = path.parent.name.rsplit("-", 1)[0]
        origin = Path(__file__).resolve().parent.parent / "rl3"
        source = origin / "training" / path.parent.name / path.name
        expected = read(origin / path.parent.name / "curve.json")[j - 1]["trajectory_sha"]
        assert sha(source) == expected
        with np.load(source, allow_pickle=False) as old:
            replay.check_archive(old, seed, j, method)
            np.testing.assert_array_equal(trace["seeds"], old["seeds"])
            fields, info = replay.evidence(cell, seed, j, trace["hit"], old["hit"], expected)
            archive, error = replay.historical_features(learner.actor, old, batch, stop, j == 1)
    save_once(
        ledger,
        **shaped,
        **fields,
        trajectory_sha=raw_hash,
        weights=WEIGHTS,
        cell=cell,
        **asdict(scale),
    )
    stop()
    if cell == "D":
        handle = update.attach_prior(learner.value, prior)
        try:
            with per_draw():
                stats = learner.train(batch, j, stop)
        finally:
            handle.remove()
    else:
        stats = replay.update(learner, batch, archive, fields, info, j, stop, demos)
    return dict(
        **meta,
        **stats,
        **info,
        safety=safety,
        motion=moves,
        credit_error=error,
        trajectory_sha=raw_hash,
        credit_sha=sha(ledger),
        mean_shaped_return=float(shaped["reward"].sum(0).mean()),
        dense_decisions=int((np.abs(shaped["reward"]) > 1e-3).sum()),
    )


@contextmanager
def install(fit, cell, demos=None):
    assert fit.rl is rl is update.rl and fit.apply_record is update.apply_record
    assert cell in STAGES and (demos is None) == (cell == "D")
    original = rl.Learner

    class ReplayOnly(original):
        def __init__(self, actor, method, seed):
            assert method in rl.SUCCESS_METHODS
            super().__init__(actor, "FPO", seed)
            assert self.value is None

        def train(self, *args, **kwargs):
            raise AssertionError("The signed PPO objective is disabled for replay")

    try:
        if cell != "D":
            rl.Learner = ReplayOnly
        fit.apply_record = partial(apply, cell, demos)
        yield
    finally:
        fit.apply_record = update.apply_record
        rl.Learner = original
