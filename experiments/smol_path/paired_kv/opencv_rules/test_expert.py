"""Synthetic RGB tests for the PushT rules and separate metrics checks."""

import unittest

import cv2
import numpy as np

from expert import CONTACT, NORMAL, Rules, measure, near


def frame(angle):
    # Draw synthetic silhouettes, with no simulator or goal marker.
    im = np.full((512, 512, 3), 255, dtype=np.uint8)
    shape = np.array(
        [-60 - 45j, 60 - 45j, 60 - 15j, 15 - 15j, 15 + 75j, -15 + 75j, -15 - 15j, -60 - 15j]
    )
    coords = 256 + 256j + np.exp(1j * np.deg2rad(angle)) * shape
    points = np.rint(np.c_[coords.real, coords.imag]).astype(np.int32)
    cv2.fillPoly(im, [points], (112, 128, 144))
    cv2.circle(im, (120, 350), 15, (65, 105, 225), -1)
    return cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)


class VisionTests(unittest.TestCase):
    def test_pose(self):
        for angle in range(-180, 180, 15):
            with self.subTest(degrees=angle):
                c, u, a = measure(frame(angle))
                self.assertLess(abs(c - 256 - 256j), 3.5)
                self.assertLess(
                    abs(np.angle(u / np.exp(1j * np.deg2rad(angle)), deg=True)), 2
                )
                self.assertLess(abs(a - 120 - 350j), 2)

    def test_contacts(self):
        self.assertEqual(len(set(CONTACT)), 76)
        for site, normal in zip(CONTACT, NORMAL, strict=True):
            gap, away = near(site)
            self.assertAlmostEqual(gap, 15)
            self.assertAlmostEqual(away, -normal)

    def test_action_contract(self):
        a, b = Rules(), Rules()
        for angle in (-170, -171, -172):
            image = frame(angle)
            before = image.copy()
            action = a.act(image)
            np.testing.assert_array_equal(image, before)
            self.assertEqual(action.shape, (2,))
            self.assertEqual(action.dtype, np.float32)
            self.assertTrue(np.all((action >= 0) & (action <= 512)))
            np.testing.assert_array_equal(action, b.act(before))

    def test_input_shape(self):
        with self.assertRaises(ValueError):
            Rules().act(np.zeros((512, 512, 3), np.uint8))
        with self.assertRaises(ValueError):
            Rules().act(np.zeros((96, 96, 3), np.float32))


class MetricsTests(unittest.TestCase):
    def test_conversion_slip_and_stall(self):
        from evaluate import score

        row = score(np.zeros((28, 3)), [0.90] * 25 + [0.89, 0.95, 0.951], True)
        self.assertTrue(row["stall24"] and row["slip"])
        self.assertEqual(row["first90"], 1)
        self.assertEqual(row["after90_steps"], 27)
        row = score(np.zeros((1, 3)), [0.96], True)
        self.assertFalse(row["stall24"] or row["slip"])
        self.assertEqual(row["after90_steps"], 0)
        row = score(np.zeros((300, 3)), [0.8] * 276 + [0.95] * 24, False)
        self.assertFalse(row["opportunity"] or row["stall24"])
        self.assertTrue(row["reach90"])
        self.assertFalse(row["success"])


if __name__ == "__main__":
    unittest.main()
