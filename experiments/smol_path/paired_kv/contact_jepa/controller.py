"""Geometry and servo code adapted from ../opencv_rules/expert.py.

Both contact ranking and push distance are driven by predicted 3D motion.
This module is the only decision stage; no goal enters training or probing.
"""

import math
import numpy as np
from expert import (
    CONTACT,
    NORMAL,
    READY,
    LENGTH,
    GOAL,
    GOAL_U,
    measure,
    near,
    blocked,
    route,
)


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

    def act(self, img):
        """Return an absolute XY command using only RGB and controller memory."""
        c, u, a = measure(img)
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
