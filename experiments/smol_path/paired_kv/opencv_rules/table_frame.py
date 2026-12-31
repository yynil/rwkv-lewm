"""Optional, stateless registration for the overhead PushT camera."""

import cv2
import numpy as np
from expert import Rules


def _offset(strips):
    # Grey table rails lie one pixel in from each side on the 96px camera.
    # Median over the middle 60 rows suppresses the T and puck. At least
    # one of the two parallel rails must be visible. A cropped image may
    # contain only the opposite rail. Never use the green target as a key.
    values = np.median(strips, axis=0)
    candidates = []
    for origin, row in [(1, values[:9]), (94, values[-9:])]:
        dark = int(np.argmin(row))
        contrast = np.median(row) - row[dark]
        if contrast >= 10:
            i = dark + (0 if origin == 1 else 87)
            candidates.append(i - origin)
    if not candidates or min(candidates) != max(candidates) or abs(candidates[0]) > 6:
        return 0
    return candidates[0]


def estimate_shift(rgb):
    if rgb.dtype != np.uint8 or rgb.shape != (96, 96, 3):
        raise ValueError("Expected one 96 x 96 RGB frame")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return _offset(gray[18:78]), _offset(gray.T[18:78])


class TableRegistered:
    """Drop-in wrapper. No calibration metadata or measured state required."""

    def __init__(self):
        self.policy = Rules()
        self.offset = None

    def act(self, rgb):
        self.offset = dx, dy = estimate_shift(rgb)
        if dx == 0 and dy == 0:
            return self.policy.act(rgb)
        rectified = cv2.warpAffine(
            rgb,
            np.float32([[1, 0, -dx], [0, 1, -dy]]),
            (96, 96),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return self.policy.act(rectified)
