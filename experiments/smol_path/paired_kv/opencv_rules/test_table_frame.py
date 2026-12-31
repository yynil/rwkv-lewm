"""Tests for optional camera registration. These do not require a simulator."""

import unittest
import cv2
import numpy as np
from expert import Rules
from table_frame import TableRegistered, estimate_shift
from test_expert import frame


class TableFrameTests(unittest.TestCase):
    def test_registration(self):
        for phi in [-167, -27, 89]:
            image = frame(phi)
            image[:, [1, 94]] = 233
            image[[1, 94], :] = 233
            expected = Rules().act(image)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    with self.subTest(phi=phi, dx=dx, dy=dy):
                        observed = cv2.warpAffine(
                            image,
                            np.float32([[1, 0, dx], [0, 1, dy]]),
                            (96, 96),
                            flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        original = observed.copy()
                        policy = TableRegistered()
                        np.testing.assert_array_equal(policy.act(observed), expected)
                        np.testing.assert_array_equal(original, observed)
                        self.assertEqual(policy.offset, (dx, dy))

    def test_no_rails(self):
        self.assertEqual(estimate_shift(frame(32)), (0, 0))

    def test_ambiguous_rails(self):
        image = frame(90)
        image[:, [3, 94]] = 233
        self.assertEqual(estimate_shift(image), (0, 0))


if __name__ == "__main__":
    unittest.main()
