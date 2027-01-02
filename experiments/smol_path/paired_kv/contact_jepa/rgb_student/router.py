"""The original geometric router and online four-step scorer, with a pose-only API.
Derived from opencv_rules/expert.py and contact_jepa/controller.py, online.py.
The policy runtime does not load the OpenCV detector, camera transforms or simulator.
"""

import math
import numpy as np
import torch
from bank import PAST, FUTURE, LENGTH, anchor, contact

GOAL_U = np.exp(1j * math.pi / 4)
GOAL = 256 + 256j + 45j * GOAL_U


def contacts():
    """Candidate puck centres at first contact and their inward normals.

    Complex x + iy uses image axes. Origin is 45 below the top edge.
    Include the radius 15 puck when constructing all eight faces.
    """
    all_contacts = []
    for x in range(-55, 56, 5):
        all_contacts.append((x - 60j, 1j))
    for x in range(-10, 11, 5):
        all_contacts.append((x + 90j, -1j))
    for sign in [-1, 1]:
        for y in (-40, -35, -30, -25, -20):
            all_contacts.append((75 * sign + y * 1j, -sign))
        for x in (35, 40, 45, 50, 55):
            all_contacts.append((x * sign + 0j, -1j))
        for y in range(5, 71, 5):
            all_contacts.append((30 * sign + 1j * y, -sign))
    return tuple(np.asarray(p, dtype=complex) for p in zip(*all_contacts))


CONTACT, NORMAL = contacts()
READY = CONTACT - 19 * NORMAL
NODES = np.array(
    [
        x * s + 1j * y
        for s in [-1, 1]
        for x, y in [(88, -73), (88, 12), (43, 12), (43, 104)]
    ]
)


def blocked(z, t, pad=18):
    """Vectorized segment intersection with the clearance boxes of the T."""
    x, y = z.real, z.imag
    dx, dy = t.real - x, t.imag - y
    idx = 1 / np.where(abs(dx) < 1e-7, 1e-7, dx)
    idy = 1 / np.where(abs(dy) < 1e-7, 1e-7, dy)

    def rect(w, lo, hi):
        a = (-w - pad - x) * idx
        b = (w + pad - x) * idx
        c = (lo - pad - y) * idy
        d = (hi + pad - y) * idy
        return np.maximum(
            0, np.maximum(np.minimum(a, b), np.minimum(c, d))
        ) < np.minimum(1, np.minimum(np.maximum(a, b), np.maximum(c, d)))

    return rect(60, -45, -15) | rect(15, -15, 75)


def route(p, t, c, u):
    """Shortest visible route around the T in the current camera frame."""
    if not blocked(p, t, 16):
        return t
    z = NODES
    r = c + u * z
    valid = (r.real >= -1) & (r.real <= 513) & (r.imag >= -1) & (r.imag <= 513)
    v = np.r_[p, z[valid], t]
    a, b = v[None, :], v[:, None]
    cost = np.where(blocked(a, b, 16.5), np.inf, abs(a - b))
    dist = cost[:, -1].copy()
    # At most eight intermediate waypoints. Only execute the first leg.
    for _ in range(len(NODES)):
        dist = np.minimum(dist, (cost + dist).min(1))
    if not np.isfinite(dist[0]):
        return None
    d = cost[0, 1:] + dist[1:]
    for k in np.argsort(d + 1e-7 * dist[1:]):
        if abs(p - v[k + 1]) > 1.0:
            return v[k + 1]
    return t


def near(p):
    """Distance to the nearest rectangle and direction away from it."""

    def clamp(x, lo, hi):
        return max(lo, min(hi, x))

    a = complex(clamp(p.real, -60, 60), clamp(p.imag, -45, -15))
    b = complex(clamp(p.real, -15, 15), clamp(p.imag, -15, 75))
    q = min((a, b), key=lambda z: abs(z - p))
    g = abs(p - q)
    return g, (p - q) / g if g > 1e-4 else p / max(1, abs(p))


def effects(pred, variant="learned"):
    assert pred.shape == (len(CONTACT), 3, 4, 3) and np.isfinite(pred).all()
    pred = pred.copy()
    if variant == "no_yaw":
        pred[..., 2] = 0
    elif variant == "shuffled":
        pred = pred[np.random.default_rng(4006).permutation(len(CONTACT))]
    elif variant == "first":
        pred = pred[:, :, :1]
    else:
        assert variant == "learned"
    avg = pred.mean((1, 2))
    mag = np.linalg.norm(avg, axis=1)
    direction = avg / np.maximum(mag[:, None], 1e-7)
    # Convert the projection in the scaled pose metric into a puck travel command.
    # Both angular and translational magnitudes come from the predictive network.
    gain = mag / np.maximum(np.linalg.norm(avg[:, :2], axis=1), 1e-7)
    return direction, np.clip(gain, 1, 2)


class ContactPolicy:
    """Create one controller per episode. Call act on each new raw frame."""

    def __init__(self, effects, goal=GOAL, heading=GOAL_U):
        self.effects = effects
        self.goal = goal
        self.heading = heading
        self.k = None
        self.issued = 0j
        self.last_p = 0j
        self.c = None
        self.u = None
        self.state = "start"
        self.counter = 0
        self.trace = {}
        self.best = math.inf
        self.stale = 0

    def act(self, pose):
        """Return a command from the learned observation and policy memory."""
        c, u, a = pose
        if c is None:
            c, u = self.c, self.u
        if a is None:
            a = self.last_p
        if c is None:
            return np.array([80, 80], np.float32)
        self.c, self.u = c, u
        p = (a - c) / u
        d = (self.goal - c) / u
        gap, normal = near(p)
        theta = math.atan2((self.heading / u).imag, (self.heading / u).real)
        # Prevent switching back and forth across the ±π wrap point.
        if (
            self.k is not None
            and self.trace
            and self.trace["theta"] * theta < 0
            and abs(theta) > 2.7
        ):
            theta = math.copysign(2 * math.pi - abs(theta), self.trace["theta"])
        e = abs(complex(abs(d), LENGTH * theta))
        if e < self.best - 0.25:
            self.best = e
            self.stale = 0
        else:
            self.stale += 1
        # Project translation and heading error onto each unit push
        # direction in the coordinates (x, y, LENGTH * angle).
        direction, gain = self.effects
        quality = direction @ np.array([d.real, d.imag, LENGTH * theta])
        rt = c + u * READY
        available = (rt.real > 1) & (rt.real < 511) & (rt.imag > 1) & (rt.imag < 511)
        distance = abs(CONTACT - p)
        # Prefer less travel and retain a good site long enough to reach it.
        score = (
            quality / max(e, 0.1) - 0.0013 * distance + 0.08 * np.exp(-distance / 25)
        )
        score[~available] -= 2
        if self.k is not None and self.counter < 16:
            score[self.k] += 0.17
        state = "back"
        for k in np.argsort(-score):
            site = CONTACT[k]
            n = NORMAL[k]
            off = (p - site) / n
            if -26 <= off.real <= 6 and abs(off.imag) < 11.0:
                advance = max(1.8, min(26.0, 0.86 * quality[k] * gain[k]))
                # Successful final contacts used short puck motions.
                # Limit nominal penetration. If already inside the estimated
                # contact line, ensure a small positive forward movement.
                if e < 9.0:
                    advance = min(advance, 3.9)
                if off.real > 0:
                    advance = max(advance, off.real + 1.5)
                target = site + n * advance
                state = "push"
                break
            if gap < 16 or blocked(p, p, 16.51):
                break
            if not available[k]:
                continue
            target = route(p, READY[k], c, u)
            if target is not None:
                state = "route"
                break
        if state == "back":
            target = p + max(1, 32 - gap) * normal
        # Move off an unproductive equilibrium. A short nudge near the
        # goal avoids repeating the same command at the pixel noise floor.
        if self.stale > 13:
            if e < 8:
                target = p + n * 3.0
            else:
                target = p * 0.32
            state = "release"
            self.stale = 0
            self.best = math.inf
            self.k = None
        if self.k != k:
            self.counter = 0
        self.counter += 1
        self.k = k
        motion = (target - p) * u
        # Compensate for pusher lag with the previous command residual.
        proposed = a + 2.7 * motion - (self.issued - self.last_p) * 0.35
        proposed = complex(
            min(512, max(0, proposed.real)), min(512, max(0, proposed.imag))
        )
        self.issued = proposed
        self.last_p = a
        self.state = state
        self.trace = dict(
            c=c,
            u=u,
            p=p,
            d=d,
            e=e,
            theta=theta,
            k=k,
            q=quality[k],
            target=target,
            n=n,
            state=state,
            a=a,
            pos=proposed,
        )
        return np.array([proposed.real, proposed.imag], dtype=np.float32)


DEPTHS = np.array([1.8, 3.9, 7.0, 12.0, 18.0, 26.0])


def clip(v):
    return np.clip(v.real, 0, 512) + 1j * np.clip(v.imag, 0, 512)


def prepare(histories, sites):
    # Coordinates, observed past commands and the site to approach. No target.
    c, u, p, issued = np.asarray(histories).transpose(2, 0, 1)
    now = p[:, -1]
    body = u[:, -1]
    rel = (now - c[:, -1]) / body
    site, n, g = contact(rel)
    frame = body * n
    base = anchor(site, n, g)
    dp = (p - now[:, None]) * frame[:, None].conj()
    dc = (c - c[:, -1:]) * frame[:, None].conj()
    da = np.angle(u * body[:, None].conj()) * LENGTH
    x = np.concatenate(
        [
            np.broadcast_to(base[:, None], (len(now), PAST + 1, 6)),
            np.stack([dp.real, dp.imag, dc.real, dc.imag, da], axis=-1) / 30,
        ],
        axis=-1,
    )
    target = clip(
        c[:, -1:]
        + body[:, None] * (CONTACT[sites, None] + NORMAL[sites, None] * DEPTHS)
    )
    first = clip(
        now[:, None]
        + 2.7 * (target - now[:, None])
        - 0.35 * (issued[:, -2:-1] - p[:, -2:-1])
    )
    plans = np.empty((*first.shape, PAST + FUTURE), complex)
    plans[:, :, :PAST] = issued[:, None, :PAST]
    plans[:, :, PAST] = first
    plans[:, :, PAST + 1 :] = target[:, :, None]
    move = (plans - now[:, None, None]) * frame[:, None, None].conj() / 40
    actions = np.stack([move.real, move.imag], axis=-1)
    return (
        np.repeat(x, len(DEPTHS), axis=0),
        actions.reshape(-1, PAST + FUTURE, 2),
        first,
        frame,
    )


@torch.no_grad()
def choose(world, queries, h):
    histories, sites, d, theta = zip(*queries)
    x, a, commands, frame = prepare(histories, np.asarray(sites))
    raw = world(
        torch.as_tensor(x, dtype=torch.float32, device="cuda"),
        torch.as_tensor(a, dtype=torch.float32, device="cuda"),
    )[0]
    pred = raw.view(len(sites), len(DEPTHS), FUTURE, 3).cpu().numpy()
    # The desired translation and rotation enter here, after the forward pass.
    shift = np.array(d) * frame.conj()
    target = np.stack([shift.real, shift.imag, np.array(theta) * LENGTH], axis=-1)
    cost = np.square(pred[:, :, :h] - target[:, None, None]).sum(-1).mean(-1)
    assert np.isfinite(cost).all()
    idx = cost.argmin(1)
    ix = np.arange(len(idx))
    return commands[ix, idx], idx
