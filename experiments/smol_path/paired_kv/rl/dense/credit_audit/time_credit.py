"""Opt-in, offline-only PyTorch credit estimator. No optimizer, actor, reward edits or launches."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Credit:
    normalized: torch.Tensor
    raw: torch.Tensor
    predicted: torch.Tensor
    dense_target: torch.Tensor
    terminal_weight: torch.Tensor


def calibrated_success(p, phi, remaining, coeff):
    """Apply the eight-parameter 'both' fit from calibration.py. One causal state at a time."""
    if len(coeff) != 8:
        raise ValueError("Expected a locked eight-parameter fit")
    if ((remaining <= 0) | (remaining > 300)).any():
        raise ValueError("Invalid clock")
    u = (phi - 0.25) * 5
    clock = remaining / 300.0
    logt = clock.log()
    w = torch.as_tensor(coeff, device=p.device, dtype=p.dtype)
    x = torch.stack(
        (torch.ones_like(u), u, u.square(), (p - 0.35) * 5, logt, clock, logt * u, clock * u),
        dim=-1,
    )
    return torch.sigmoid((x * w).sum(-1))


@torch.no_grad()
def estimate(count, binary, phi, p, start_coverage, *, base=0.95, near=None, coeff=None):
    """p is the original pre-update V+Phi. Compute targets without touching either network.

    A fixed lambda has near=None. The optional local trace uses the current (pre-action)
    coverage already present in the reward archive. No value or schedule is fed to the actor.
    """
    valid = count > 0
    if count.ndim != 2 or any(x.shape != count.shape for x in (binary, phi, p, start_coverage)):
        raise ValueError("Inconsistent shapes")
    if not (0 <= base <= 1 and (near is None or 0 <= near <= 1)):
        raise ValueError("Invalid lambda")
    if (
        (count < 0).any()
        or (count > 8).any()
        or count.is_floating_point()
        or not valid[0].all()
        or (valid[1:] & ~valid[:-1]).any()
    ):
        raise ValueError("Invalid padding")
    if any(not x.isfinite().all() for x in (binary, phi, p, start_coverage)):
        raise ValueError("Non-finite input")
    last = valid & ~torch.cat((valid[1:], torch.zeros_like(valid[:1])))
    if not ((binary == 0) | (binary == 1)).all() or binary[~last].any():
        raise ValueError("Invalid success event")
    if (
        ((count != 8) & valid & ~last).any()
        or ((count.sum(0) != 300) & (binary.sum(0) == 0)).any()
        or (count.sum(0) > 300).any()
    ):
        raise ValueError("Incomplete or prolonged rollout")
    if ((start_coverage[valid] < 0) | (start_coverage[valid] > 0.95)).any():
        raise ValueError("Invalid starting overlap")
    pre = (300 - (count.cumsum(0) - count)).to(p.dtype)
    pred = p if coeff is None else calibrated_success(p, phi, pre.masked_fill(~valid, 1), coeff)
    pred = pred * valid
    td = binary + torch.cat((pred[1:], torch.zeros_like(pred[:1]))) - pred
    lam = torch.full_like(p, base)
    if near is not None:
        lam.masked_fill_(start_coverage >= 0.90, near)
    raw = torch.zeros_like(p)
    weight = torch.zeros_like(p)
    tail = torch.zeros_like(p[0])
    influence = torch.zeros_like(tail)
    for t in range(len(p) - 1, -1, -1):
        tail = (td[t] + lam[t] * tail) * valid[t]
        raw[t] = tail
        influence = torch.where(last[t], torch.ones_like(tail), lam[t] * influence) * valid[t]
        weight[t] = influence
    active = raw[valid]
    normalized = (raw - active.mean()) / active.std(correction=0).clamp_min(1e-5) * valid
    return Credit(normalized, raw, pred, (raw + pred - phi) * valid, weight)
