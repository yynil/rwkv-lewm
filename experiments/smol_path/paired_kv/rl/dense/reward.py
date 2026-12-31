"""PushT potential shaping at gamma=1. Fit only on independent, successful SFT rollouts."""

from dataclasses import dataclass

import numpy as np

LIMIT = 0.95
HORIZON = 300
INTERVAL = 8
NAMES = ("approach", "translation", "rotation", "overlap", "precision")
WEIGHTS = (0.03, 0.10, 0.07, 0.14, 0.16)
# Local centroid along the T stem, using the two non-overlapping rectangles.
CENTER_Y = (120 * 30 * 15 + 30 * 90 * 75) / (120 * 30 + 30 * 90)


@dataclass(frozen=True)
class Scale:
    gap: float
    translation: float
    radians: float
    half_coverage: float

    def __post_init__(self):
        x = (self.gap, self.translation, self.radians, self.half_coverage)
        if not np.isfinite(x).all() or min(x) <= 0 or not 0.65 <= self.half_coverage <= 0.90:
            raise ValueError("Invalid SFT calibration")

    @property
    def power(self):
        return np.log(0.5) / np.log(self.half_coverage / LIMIT)


def geometry(state):
    """Compute distances in simulator units from current state only."""
    s = np.asarray(state, dtype=np.float64)
    if s.shape[-1] < 9 or not np.isfinite(s).all() or ((s[..., 8] < 0) | (s[..., 8] > 1)).any():
        raise ValueError("Invalid PushT state")
    x, y, theta, px, py, gx, gy, gt = np.moveaxis(s[..., :8], -1, 0)
    sin, cos = np.sin(theta), np.cos(theta)
    # Circle of radius 15 against the two rectangles of gym-pusht's T in body coordinates.
    u = np.abs(cos * (px - x) + sin * (py - y))
    v = -sin * (px - x) + cos * (py - y)
    bar = np.hypot(np.maximum(u - 60, 0), np.maximum(np.abs(v - 15) - 15, 0))
    stem = np.hypot(np.maximum(u - 15, 0), np.maximum(np.abs(v - 75) - 45, 0))
    gap = np.maximum(np.minimum(bar, stem) - 15, 0)
    dist = np.hypot(x - gx - CENTER_Y * (sin - np.sin(gt)), y - gy + CENTER_Y * (cos - np.cos(gt)))
    angle = np.abs(np.arctan2(np.sin(theta - gt), np.cos(theta - gt)))
    return gap, dist, angle


def fit_scale(successes):
    """One vote per success, independent of trajectory duration. Never use audit outcomes."""
    start, before = [], []
    for states in successes:
        if len(states) < 2 or states[-1, 8] <= LIMIT or (states[:-1, 8] > LIMIT).any():
            raise ValueError("Expected a trajectory ending at the first success")
        start.append(geometry(states[0]))
        before.append(states[max(0, len(states) - 1 - INTERVAL), 8])
    if len(start) < 20:
        raise ValueError("Too few calibration successes")
    return Scale(
        *map(float, np.median(start, axis=0)), float(np.clip(np.median(before), 0.65, 0.9))
    )


def potential(states, scale):
    """One causal episode, including its reset. No future pose enters earlier scores."""
    gap, dist, angle = geometry(states)
    u = np.minimum(states[..., 8] / LIMIT, 1.0)
    near = np.exp2(-dist / scale.translation)
    # A moving pusher must not cancel a bad push by getting closer to the T.
    # At first motion, lock the approach term at this decision's *starting*
    # value. No new approach credit for the push itself or later recontacts.
    approach = np.exp2(-gap / scale.gap) * (1 - u[0]) ** 2
    changed = np.any(np.abs(states[:, :3] - states[0, :3]) > 1e-8, axis=1)
    if changed.any():
        first = int(changed.argmax())
        approach[first:] = approach[((first - 1) // INTERVAL) * INTERVAL]
    parts = (
        approach,
        near,
        near * np.exp2(-angle / scale.radians),
        u,
        u**scale.power,
    )
    return np.stack(parts, axis=-1) * WEIGHTS


def unpack(trace):
    length = np.asarray(trace["lengths"])
    states = trace["state"]
    if length.ndim != 1 or length.dtype.kind not in "iu" or not len(length):
        raise ValueError("Invalid episode lengths")
    if not ((length > 0) & (length <= HORIZON)).all() or len(states) != (length + 1).sum():
        raise ValueError("State boundaries do not match episode lengths")
    return np.split(states, np.cumsum(length + 1)[:-1])


def score(trace, scale):
    """Return per-frame, per-transition and [decision, batch] training targets.

    Keep geometric progress and terminal settlement separate for replay audits.
    End the potential at zero on BOTH success and finite-horizon timeout.
    """
    episodes = unpack(trace)
    flags = np.asarray(trace["hit"])
    if flags.shape != (len(episodes),) or flags.dtype != np.bool_:
        raise ValueError("Invalid success flags")
    num = max((len(s) - 2) // INTERVAL + 1 for s in episodes)
    count = np.zeros((num, len(episodes)), dtype=np.int64)
    reward, phi, hit = np.zeros((3, *count.shape))
    parts, deltas, settle, events = [], [], [], []
    for i, s in enumerate(episodes):
        n = len(s) - 1
        if (s[:-1, 8] > LIMIT).any() or flags[i] != (s[-1, 8] > LIMIT):
            raise ValueError("Inconsistent first hit")
        if n != HORIZON and not flags[i]:
            raise ValueError("An interrupted trajectory cannot count as a timeout")
        if not np.array_equal(s[:, 5:8], np.broadcast_to(s[0, 5:8], (n + 1, 3))):
            raise ValueError("Goal changed during rollout")
        val = potential(s, scale)
        diff = np.diff(val, axis=0)
        terminal, success = np.zeros((2, n))
        terminal[-1] = -val[-1].sum()
        success[-1] = float(flags[i])
        steps = diff.sum(axis=1) + terminal + success
        start = np.arange(0, n, INTERVAL)
        k = len(start)
        count[:k, i] = np.diff(np.r_[start, n])
        reward[:k, i] = np.add.reduceat(steps, start)
        _, distance, angle = geometry(s[start])
        retreat = (np.diff(s[start, 8]) < -1e-8) & (np.diff(distance) >= 0) & (np.diff(angle) >= 0)
        if (reward[: k - 1, i][retreat] > 1e-9).any():
            raise ValueError("Reward for a strictly worse pose")
        phi[:k, i] = val[start].sum(axis=1)
        hit[k - 1, i] = success[-1]
        parts.append(val)
        deltas.append(diff)
        settle.append(terminal)
        events.append(success)
    # Independent decision-level identity also checks partial final intervals and padding.
    expected = hit + np.vstack((phi[1:], np.zeros_like(phi[:1]))) - phi
    np.testing.assert_allclose(reward, expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(reward.sum(0) + phi[0], flags, atol=2e-12, rtol=0)
    return {
        "components": np.concatenate(parts),
        "progress": np.concatenate(deltas),
        "settlement": np.concatenate(settle),
        "success_event": np.concatenate(events),
        "reward": reward,
        "count": count,
        "baseline": phi,
        "binary": hit,
    }
