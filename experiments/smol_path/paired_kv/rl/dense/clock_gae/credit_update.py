"""Isolated adapter around the same D collector, original FPO optimizer and critic."""

from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
import rl_policy as rl
import torch
import update
from factorial import calibration_stats, flags, fold, inputs, motion, sha, verify_credit
from integrity import measure
from reward import WEIGHTS, score
from time_credit import estimate
from traces import save_once


@torch.no_grad()
def prepare(learner, batch, trace, shaped, cell):
    clock, adaptive = flags(cell)
    count = batch["count"]
    dev = count.device
    binary = batch["reward"]
    live = count > 0
    for x, k in ((count, "count"), (binary, "binary")):
        torch.testing.assert_close(
            x, torch.as_tensor(shaped[k], device=dev, dtype=x.dtype), atol=0, rtol=0
        )
    # The in-memory collector returns sensor data. The archive adds decision metadata.
    for key in ("count", "binary"):
        if key in trace:
            np.testing.assert_array_equal(trace[key], shaped[key])
    rl.success_rewards(binary, count)
    phi = torch.as_tensor(shaped["baseline"], device=dev, dtype=torch.float32)
    # Keep the exact replay boundary in float64. No rounding around the .90 switch.
    cov = inputs({**trace, "count": shaped["count"]})
    start = torch.as_tensor(cov, dtype=torch.float64, device=dev)
    raw = learner.value(batch["v"], batch["w"], batch["p"], rl.remaining_budget(count))
    prior = phi
    if clock:
        coeff = torch.tensor(fold(learner.seed)["coeff"], dtype=torch.float64, device=dev)
        tau = (300 - (count.cumsum(0) - count)).masked_fill(~live, 1).double() / 300.0
        u = (torch.as_tensor(shaped["baseline"], device=dev) - 0.25) * 5
        log = tau.log()
        x = torch.stack([torch.ones_like(u), u, u.square(), log, tau, log * u, tau * u], -1)
        prior = torch.sigmoid((x * coeff).sum(-1)).float() * live
    p = raw + prior
    out = estimate(count, binary, phi, p, start, base=0.95, near=0.5 if adaptive else None)
    lam = torch.where((start >= 0.90) & adaptive, 0.50, 0.95) * live
    fields = {
        "prior": prior,
        "residual": raw,
        "pre_update": p,
        "start_coverage": start,
        "lam": lam,
        "advantage": out.normalized,
        "value_target": out.dense_target,
        "residual_target": (out.raw + raw) * live,
    }
    fields = {k: v.detach().cpu().numpy() for k, v in fields.items()}
    error = verify_credit({**shaped, **fields}, cov, cell, learner.seed)
    return prior, p, out, fields, error


@contextmanager
def inject(learner, batch, prior, p, out):
    """The hook shifts both fitted and pre-update predictions. Only one learner in this process."""
    assert rl.GAE_LAMBDA == 0.95 and rl.Learner.train.__globals__["gae"] is rl.gae
    original = rl.gae
    handle = update.attach_prior(learner.value, prior)
    calls = []

    def selected(rewards, values, active):
        assert (
            not calls
            and torch.equal(rewards, batch["reward"])
            and torch.equal(active, batch["count"] > 0)
        )
        torch.testing.assert_close(values, p, atol=1e-6, rtol=1e-6)
        calls.append(1)
        return out.normalized, out.raw + values

    rl.gae = selected
    try:
        yield
        assert calls == [1]
    finally:
        rl.gae = original
        handle.remove()


def apply(cell, learner, j, scale, stop, batch, meta, trace, path):
    assert learner.success_only and learner.flow_ratio and learner.value.clock
    assert (rl.HORIZON, rl.EXEC, rl.PASSES, rl.GAE_LAMBDA) == (300, 8, 2, 0.95)
    shaped = score(trace, scale)
    safety = measure(trace, shaped)
    moves = motion(trace)
    assert moves["successes"] == safety["converted"] and moves["reach90"] == safety["peak90"]
    prior, p, out, fields, error = prepare(learner, batch, trace, shaped, cell)
    raw_hash = sha(path)
    credit = path.with_suffix(".credit.npz")
    save_once(
        credit,
        **shaped,
        **fields,
        trajectory_sha=raw_hash,
        weights=WEIGHTS,
        cell=cell,
        **asdict(scale),
    )
    stop()
    with inject(learner, batch, prior, p, out):
        stats = learner.train(batch, j, stop)
    return dict(
        **meta,
        **stats,
        safety=safety,
        motion=moves,
        clock=calibration_stats({**fields, **shaped}),
        credit_error=error,
        trajectory_sha=raw_hash,
        credit_sha=sha(credit),
        mean_shaped_return=float(shaped["reward"].sum(0).mean()),
        dense_decisions=int((np.abs(shaped["reward"]) > 1e-3).sum()),
    )


@contextmanager
def install(fit, cell):
    from functools import partial

    assert fit.apply_record is update.apply_record and fit.rl is rl is update.rl
    fit.apply_record = partial(apply, cell)
    try:
        yield
    finally:
        fit.apply_record = update.apply_record
