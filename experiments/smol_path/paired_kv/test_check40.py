"""The same units must be paired at training and evaluation time."""

import unittest
import numpy as np

from check40 import verify_pair, validate_trial
from report40 import differences
from study_report import NAMES


class TestChecks(unittest.TestCase):
    def test_uneven_running_pair(self):
        traces = {name: {20000: name[-4:], 20040: name[-4:] + "x"} for name in NAMES}
        traces[NAMES[0]][20050] = "still running"
        self.assertEqual(verify_pair(traces, False), {1000: 20040, 2000: 20040})
        with self.assertRaises(AssertionError):
            verify_pair(traces, True)
        traces[NAMES[2]][20040] = "different"
        with self.assertRaises(AssertionError):
            verify_pair(traces, False)

    def test_reject_wrong_start_or_noise(self):
        rows = [
            dict(seed=i, success=False, steps=300, coverage=0.5, outside=0)
            for i in range(73000, 73100)
        ]
        blocks = [
            dict(start_sha=f"{i:064d}", first_noise_sha="c" * 64, calls=38) for i in range(10)
        ]
        record = dict(
            rows=rows,
            blocks=blocks,
            spec={},
            sha="d" * 64,
            step=40000,
            summary=dict(
                n=100,
                rate=0,
                successes=0,
                outside=0,
                steps=30000,
                coverage=0.5,
                ci95=[0, 0.03699349820698571],
            ),
        )
        anchors = {}
        validate_trial(record, {}, 40000, 73000, anchors)
        with self.assertRaises(ValueError):
            validate_trial(record, {}, 40000, 1000, anchors)
        blocks[1]["first_noise_sha"] = "b" * 64
        with self.assertRaises(AssertionError):
            validate_trial(record, {}, 40000, 73000, anchors)

    def test_seeds_are_paired_within_each_start(self):
        trials = {}
        for name in NAMES:
            for step in (20000, 40000):

                def hit(i):
                    return (i % 2 == 0) ^ name.endswith("2000") ^ (step == 20000)

                trials[name, step] = dict(
                    rows=[dict(seed=i, success=hit(i), coverage=float(hit(i))) for i in range(100)]
                )
        changes = list(differences(trials))
        self.assertEqual(len(changes), 3)
        for _, change, low, high in changes:
            np.testing.assert_array_equal([change, low, high], np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
