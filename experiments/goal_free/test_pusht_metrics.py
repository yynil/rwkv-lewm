import unittest
from pusht_metrics import CONDITIONS, SEEDS, WEIGHTS, compare, paired, summarize


def fixture(hits):
    return [dict(seed=i, success=i in hits, steps=120 if i in hits else 300,
                 coverage=0.96 if i in hits else 0.9) for i in SEEDS]


class TestPushT(unittest.TestCase):
    def test_direction_and_seed_join(self):
        a = fixture({1000, 1001})
        b = fixture({1001, 1002, 1003})
        result = paired(a, b[::-1])
        self.assertEqual((result["gained"], result["lost"], result["unchanged"]), (2, 1, 97))
        self.assertEqual(result["delta_pp"], 1.0)
        self.assertEqual(paired(a, a)["exact_p"], 1.0)
        self.assertAlmostEqual(paired(fixture(set()), fixture(set(SEEDS[:6])))["exact_p"], 0.03125)

    def test_no_partial_comparisons(self):
        complete = {c: fixture(set()) for c in CONDITIONS}
        self.assertFalse(compare({"0.01": complete}))
        groups = {w: dict(complete) for w in WEIGHTS}
        self.assertEqual(len(compare(groups)), 2)
        del groups["0.03"]["noise"]
        self.assertFalse(compare(groups))

    def test_results_and_protocol(self):
        out = summarize(fixture(set(SEEDS[:50])))
        self.assertAlmostEqual(out["wilson95"][0], 0.40383, places=4)
        self.assertEqual(out["rate"], 0.5)
        for change in (dict(seed=1001), dict(steps=50), dict(coverage=0.99),
                       dict(coverage=float("nan")), dict(success=1)):
            rows = fixture(set())
            rows[0].update(change)
            with self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
