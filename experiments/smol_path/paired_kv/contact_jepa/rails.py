"""Estimate a small static motion of the 96px camera from only the grey table rails."""

import numpy as np


def estimate(rgb):
    # The nominal camera maps each rail to lines with centres about 46.75
    # pixels from the optical centre. Ignore non-neutral and white pixels.
    ch = rgb.astype(float)
    mass = np.where(np.ptp(ch, axis=2) <= 1, 255 - ch.mean(2), 0.0)
    q = np.arange(96) - 47.5
    groups = []
    for dim, strip in enumerate((mass, mass.T)):
        for sign in (-1, 1):
            # Stay away from the corners where the two rails meet.
            pixels = strip[:, q * sign >= 29]
            amt = pixels.sum(1)
            valid = (abs(q) < 29) & (amt >= 26) & (amt <= 35)
            if valid.sum() < 7:
                continue
            along = q[valid]
            across = (pixels[valid] @ q[q * sign >= 29]) / amt[valid]
            groups.append((dim, sign, along if dim == 0 else -along, across))
    if set(g[0] for g in groups) != {0, 1}:
        return None
    num = den = 0.0
    for _, _, a, b in groups:
        num += ((a - a.mean()) * (b - b.mean())).sum()
        den += np.square(a - a.mean()).sum()
    slope = num / den
    theta = np.arctan(slope)
    if abs(theta) > np.deg2rad(22):
        return None
    shifts = [[], []]
    for dim, sign, a, b in groups:
        offsets = b - slope * a
        radius = (46.759 if dim == 0 else 46.741) / np.cos(theta)
        shifts[dim].extend(offsets - sign * radius)
    u, v = [np.median(ch) for ch in shifts]
    dx = (u + slope * v) / (1 + slope**2)
    dy = (v - slope * u) / (1 + slope**2)
    return float(dx), float(dy), float(np.rad2deg(theta))
