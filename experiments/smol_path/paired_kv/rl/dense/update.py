"""An opt-in, archive-first FPO update using the sealed D implementation unchanged."""

from dataclasses import asdict
from hashlib import sha256

import numpy as np
import rl_policy as rl
import torch
from explore import record_batch
from reward import HORIZON, INTERVAL, WEIGHTS, score
from traces import save_once


def attach_prior(value, phi):
    """Add a detached state baseline to the value *output*, never to model inputs.

    D evaluates the value head on all decisions, then on each time slice during
    fitting. The pre-decision budget identifies the slice independently of order.
    The last active interval may be shorter than eight. Padded entries are masked.
    """
    phi = phi.detach()
    cols = torch.arange(phi.shape[1], device=phi.device)

    def add(_module, args, out):
        if out.shape == phi.shape:
            return out + phi
        if out.shape != cols.shape or len(args) != 4:
            raise ValueError("Unexpected D critic interface")
        time = ((1 - args[-1].squeeze(-1)) * (HORIZON / INTERVAL)).round().long()
        return out + phi[time.clamp(0, len(phi) - 1), cols]

    return value.register_forward_hook(add)


@torch.no_grad()
def credit(value, batch, shaped):
    """Check equivalence with explicit dense GAE before permitting any parameter update."""
    count, binary = batch["count"], batch["reward"]
    device = count.device
    active = count > 0
    torch.testing.assert_close(count, torch.as_tensor(shaped["count"], device=device))
    torch.testing.assert_close(binary, torch.as_tensor(shaped["binary"], device=device).float())
    rl.success_rewards(binary, count)
    inputs = tuple(batch[k] for k in ("v", "w", "p")) + (rl.remaining_budget(count),)
    raw = value(*inputs)
    phi = torch.as_tensor(shaped["baseline"], dtype=raw.dtype, device=device)
    dense = torch.as_tensor(shaped["reward"], dtype=raw.dtype, device=device)
    adv, target = rl.gae(dense, raw, active)
    equivalent, shifted = rl.gae(binary, raw + phi, active)
    torch.testing.assert_close(adv, equivalent, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(target[active], (shifted - phi)[active], atol=1e-5, rtol=1e-5)
    return phi, {
        "pre_update": (raw + phi).cpu().numpy(),
        "advantage": adv.cpu().numpy(),
        "value_target": target.cpu().numpy(),
    }


def update(learner, pool, j, folder, scale, tr, stop, digest, validate, summarize):
    """One update. Checkpoint with rl_state.save in a NEW run, never in a D folder."""
    if not learner.success_only or not learner.flow_ratio or not learner.value.clock:
        raise ValueError("Requires D-style FPO, GAE and the independent clocked critic")
    if (rl.HORIZON, rl.EXEC) != (HORIZON, INTERVAL):
        raise ValueError("Updated decision timing requires a new audit")
    policy = tr.digest(tr.saved_state(learner.net))
    batch, meta, trace, path = record_batch(
        pool,
        learner.actor,
        learner.seed,
        j,
        learner.method,
        folder,
        policy,
        stop,
        digest,
        validate,
        summarize,
    )
    return apply_record(learner, j, scale, stop, batch, meta, trace, path)


def apply_record(learner, j, scale, stop, batch, meta, trace, path):
    """Score a recorded batch after the paired checks and before optimization."""
    from integrity import measure

    if not learner.success_only or not learner.flow_ratio or not learner.value.clock:
        raise ValueError("Invalid D learner")
    if (rl.HORIZON, rl.EXEC) != (HORIZON, INTERVAL):
        raise ValueError("Decision timing changed")
    shaped = score(trace, scale)
    safety = measure(trace, shaped)
    phi, audit = credit(learner.value, batch, shaped)
    raw_hash = sha256(path.read_bytes()).hexdigest()
    reward_path = path.with_suffix(".credit.npz")
    save_once(
        reward_path, **shaped, **audit, trajectory_sha=raw_hash, weights=WEIGHTS, **asdict(scale)
    )
    stop()
    # gamma=1, zero terminal potential. TD(hit, V+phi) = TD(hit+delta_phi, V).
    # The critic's regression target shifts by the same constant. The original
    # success-only Brier diagnostic continues to use predicted success, V+phi.
    handle = attach_prior(learner.value, phi)
    try:
        stats = learner.train(batch, j, stop)
    finally:
        handle.remove()
    return dict(
        **meta,
        **stats,
        safety=safety,
        trajectory_sha=raw_hash,
        credit_sha=sha256(reward_path.read_bytes()).hexdigest(),
        mean_shaped_return=float(shaped["reward"].sum(0).mean()),
        dense_decisions=int((np.abs(shaped["reward"]) > 1e-3).sum()),
    )
