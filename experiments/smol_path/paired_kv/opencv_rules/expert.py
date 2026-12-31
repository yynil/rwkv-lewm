"""A deterministic RGB controller for the fixed PushT table. No simulator imports."""

import math
import numpy as np
import cv2


S = 512 / 96
ROOTS = np.exp(2j * np.pi * np.arange(3) / 3)
GOAL_ANGLE = math.pi / 4
GOAL_U = np.exp(1j * GOAL_ANGLE)
GOAL = 256 + 256j + 45j * GOAL_U


def measure(rgb):
    """Dark blue-grey crossbar and stem, and royal blue pusher, from the same image."""
    if rgb.dtype != np.uint8 or rgb.shape != (96, 96, 3):
        raise ValueError("PushT requires one 96 x 96 uint8 RGB frame")
    r, g, b = cv2.split(rgb)
    br = cv2.subtract(b, r)
    bg = cv2.subtract(b, g)
    block = cv2.bitwise_and(cv2.inRange(br, 16, 57), cv2.inRange(bg, 1, 31))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(block)
    if n > 2:
        block = (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8)
    puck = cv2.inRange(br, 61, 255)
    p = cv2.moments(puck, True)
    if p["m00"]:
        pusher = complex(p["m10"] / p["m00"] + 0.5, p["m01"] / p["m00"] + 0.5) * S
    else:
        pusher = None
    m = cv2.moments(block, True)
    if m["m00"] < 20:
        return None, None, pusher
    center = complex(m["m10"] / m["m00"] + 0.5, m["m01"] / m["m00"] + 0.5) * S - 0.5 - 0.5j
    # A rotation of θ turns the third complex central moment by 3θ.
    # Test the three possible angles against the two rectangles of the T.
    third = complex(m["mu30"] - 3 * m["mu12"], 3 * m["mu21"] - m["mu03"])
    a = math.atan2(third.real, -third.imag) / 3
    choices = complex(math.cos(a), math.sin(a)) * ROOTS
    iy, ix = np.nonzero(block)
    z = (ix + 0.5 + 1j * (iy + 0.5)) * S - 0.5 - 0.5j - center
    local = z[None, :] * choices.conjugate()[:, None] + 40.5j
    x, y = np.abs(local.real), local.imag
    e = np.minimum(
        np.maximum(x - 60, np.abs(y - 15) - 15), np.maximum(x - 15, np.abs(y - 75) - 45)
    )
    unit = choices[np.minimum(np.maximum(e - 1.5, 0), 6).sum(1).argmin()]
    # Offset the silhouette centroid to the rotation centre. The small
    # correction accounts for the border drawn around the physical T.
    return center + 3.8j * unit, complex(unit), pusher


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
LEVER = (CONTACT.conj() * NORMAL).imag
# Isolated contacts in the training archive had a median turn / (lever
# x normal translation) of 0.000332. Use the rounded reciprocal for scale.
LENGTH = math.sqrt(3000.0)
NORM = np.sqrt(1 + (LEVER / LENGTH) ** 2)
READY = CONTACT - 19 * NORMAL
NODES = np.array(
    [x * s + 1j * y for s in [-1, 1] for x, y in [(88, -73), (88, 12), (43, 12), (43, 104)]]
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
        return np.maximum(0, np.maximum(np.minimum(a, b), np.minimum(c, d))) < np.minimum(
            1, np.minimum(np.maximum(a, b), np.maximum(c, d))
        )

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


class Rules:
    """Create one controller per episode. Call act on each new raw frame."""

    def __init__(self):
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
        d = (GOAL - c) / u
        gap, normal = near(p)
        theta = math.atan2((GOAL_U / u).imag, (GOAL_U / u).real)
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
        quality = ((d * NORMAL.conj()).real + LEVER * theta) / NORM
        rt = c + u * READY
        available = (rt.real > 1) & (rt.real < 511) & (rt.imag > 1) & (rt.imag < 511)
        distance = abs(CONTACT - p)
        # Prefer less travel and retain a good site long enough to reach it.
        score = quality / max(e, 0.1) - 0.0013 * distance + 0.08 * np.exp(-distance / 25)
        score[~available] -= 2
        if self.k is not None and self.counter < 16:
            score[self.k] += 0.17
        state = "back"
        for k in np.argsort(-score):
            site = CONTACT[k]
            n = NORMAL[k]
            off = (p - site) / n
            if -26 <= off.real <= 6 and abs(off.imag) < 11.0:
                advance = max(1.8, min(26.0, 0.86 * quality[k] * NORM[k]))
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
        proposed = complex(min(512, max(0, proposed.real)), min(512, max(0, proposed.imag)))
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
