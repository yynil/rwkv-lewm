"""Pure NumPy checks for weighting and the 8-step execution boundary."""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ledger_check import target_share, weights


class Checks(unittest.TestCase):
    def test_last_short_window(self):
        length = np.array([8, 9, 16, 40, 49])
        w = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(target_share(length, w, 8), 1 / 18)
        self.assertAlmostEqual(target_share(length, w, 40), 1 / 9)
        self.assertAlmostEqual(target_share(length, np.zeros(len(w)), 8), 0)
        self.assertAlmostEqual(target_share(length, np.eye(5)[0], 8), 0)

    def test_group(self):
        a = np.array([1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0], dtype=bool)
        np.testing.assert_allclose(weights(a, "B"), a / 8)
        np.testing.assert_allclose(
            weights(a, "C"), np.array([0, 0, 0, 0, 3, 0, 0, 0, 1, 1, 1, 0]) / 6
        )
        self.assertEqual(weights(np.ones(8), "C").sum(), 0)

    def test_arbitrary_endpoints(self):
        rng = np.random.default_rng(5689)
        for stride in (8, 40):
            length = rng.integers(1, 301, size=300)
            w = rng.dirichlet(np.ones(len(length)))
            per = []
            for n in length:
                windows = [list(range(s, min(s + 50, n))) for s in range(0, n, stride)]
                per.append(np.mean([len(win[8:]) / len(win) for win in windows]))
            self.assertAlmostEqual(target_share(length, w, stride), np.dot(per, w))


if __name__ == "__main__":
    unittest.main()
