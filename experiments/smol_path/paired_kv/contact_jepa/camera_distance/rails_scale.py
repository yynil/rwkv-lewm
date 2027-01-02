"""Optional scale correction for stationary overhead cameras, relying on known table geometry."""

from pathlib import Path
import argparse
from unittest.mock import patch
import numpy as np
import distance


def estimate(rgb):
    # Use all four dark rims. The simulated rim is centered 251 units from
    # the known table center. The camera is assumed vertical and centered.
    # Profile all four rims starting at the OUTSIDE of each edge.
    # The median along each strip removes moving objects on this plain board.
    g = rgb[:, :, 1]
    strips = np.stack([v[:19, 21:-21] for v in (g, g[::-1], g.T, g.T[::-1])])
    level = np.median(strips, axis=2)
    delta = np.maximum(level[:, :1] - level, 0.0)
    mass = delta.sum(1)
    if mass.min() < 9:
        return 1.0
    values = delta @ (47.5 - np.arange(19)) / mass
    if np.ptp(values) > 1.0:
        return 1.0
    return np.mean(values) / (48 * 251 / 256)


def run(out, first, n, modes):
    import expert

    measure = expert.measure

    def corrected(x):
        c, u, a = measure(x)
        scale = estimate(x)
        if a is not None:
            a = 256 + 256j + (a - 256 - 256j) / scale
        if c is not None:
            c = 255.5 + 255.5j + (c - 255.5 - 255.5j - 3.8j * u) / scale + 3.8j * u
        return c, u, a

    with patch.object(expert, "measure", corrected):
        distance.run(None, out, n, first, modes, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=42000000)
    p.add_argument("--n", type=int, default=100)
    p.add_argument(
        "--modes",
        nargs="+",
        default="flat100 flat095 flat105 flat090 flat110 flat125".split(),
    )
    run(**vars(p.parse_args()))
