"""Per-environment PushT cadence. The gate sees only current pixels and measured pusher position."""

import numpy as np

CLOCK = 300
RULE = {"image": 96, "center_distance": 19.5, "green2": 16, "green4": 46, "periods": [2, 4, 8]}


def period(rgb, xy):
    if rgb.dtype != np.uint8 or rgb.shape != (len(xy), 96, 96, 3) or xy.shape != (len(xy), 2):
        raise ValueError("Expected PushT RGB and pusher positions")
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite proprioception")
    r, g, b = rgb.transpose(3, 0, 1, 2).astype(np.int16)
    obj = (b - r >= 23) & (b - r <= 57) & (b - g >= 8) & (b - g <= 30) & (r > 98) & (r < 180)
    visible = ((g - r > 38) & (g - b > 38)).sum((1, 2))
    i, y, x = np.where(obj)
    d2 = ((x + 0.5) * (512 / 96) - xy[i, 0]) ** 2 + ((y + 0.5) * (512 / 96) - xy[i, 1]) ** 2
    dist = np.full(len(xy), np.inf)
    np.minimum.at(dist, i, d2)
    area = obj.sum((1, 2))
    close = (dist <= RULE["center_distance"] ** 2) & (area >= 120) & (area <= 340)
    return np.where(
        close & (visible <= RULE["green2"]), 2, np.where(close & (visible <= RULE["green4"]), 4, 8)
    )


def refresh(t, alive, previous, rgb, xy, adaptive):
    # Never interrupt an approach merely because an earlier image was near contact.
    age = t - previous
    if t % 2:
        return np.zeros_like(alive)
    due = alive & (age == 8)
    check = alive & ((age == 2) | (age == 4))
    if adaptive and check.any():
        due[check] = age[check] >= period(rgb[check], xy[check])
    if (alive & ((age > 8) | (age < 0))).any():
        raise ValueError("Invalid plan age")
    return due


def outcome(s, hit, refreshes):
    """Episode statistics use physical frames, independent of decision frequency."""
    n = len(s) - 1
    c = s[:, 8]
    if not (
        0 < n <= CLOCK
        and (n == CLOCK or hit)
        and bool(c[-1] > 0.95) == hit
        and not (c[:-1] > 0.95).any()
    ):
        raise ValueError("Invalid episode termination")
    if not (len(refreshes) == n and refreshes[0]):
        raise ValueError("Missing first decision")
    start = np.flatnonzero(refreshes)
    k = np.diff(np.r_[start, n])
    if not (np.isin(k[:-1], RULE["periods"]).all() and 1 <= k[-1] <= 8):
        raise ValueError("Invalid execution period")
    idx = np.flatnonzero(c[1:] >= 0.90) + 1
    reached = bool(len(idx))
    t = int(idx[0]) if reached else None
    # The entire 24-action window stays above threshold and stationary relative to its first pose.
    long = False
    if t is not None and n - t >= 24:
        w = np.lib.stride_tricks.sliding_window_view(s[t:, :3], 25, axis=0)
        stays = np.max(abs(w - w[:, :, :1]), axis=(1, 2)) < 1e-7
        high = np.lib.stride_tricks.sliding_window_view(c[t:], 25).min(1) >= 0.90
        long = bool((stays & high).any())
    opportunity = reached and t <= CLOCK - 24
    return {
        "reach90": reached,
        "first90": t,
        "opportunity": opportunity,
        "stall24": long,
        "slip": bool(reached and (c[t:] < 0.9).any()),
        "final": float(c[-1]),
        "calls": len(start),
        "k2": int((k[:-1] == 2).sum()),
        "k4": int((k[:-1] == 4).sum()),
        "k8": int((k[:-1] == 8).sum()),
    }


def summary(rows):
    return dict(
        n=len(rows),
        successes=sum(x["success"] for x in rows),
        peak=float(np.mean([x["coverage"] for x in rows])),
        **{
            k: sum(int(x[k]) for x in rows)
            for k in (
                "reach90",
                "opportunity",
                "stall24",
                "slip",
                "calls",
                "k2",
                "k4",
                "k8",
                "steps",
            )
        },
    )
