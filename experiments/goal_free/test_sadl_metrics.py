"""CPU tests for validation anchors, action comparisons and epoch pairing."""
import unittest
from sadl_metrics import SPECTRUM, WEIGHTS, action_metrics, matched_deltas, summarize


def validation(epoch):
    data = {"epoch": epoch, "windows": 2572, "bn": "raw"}
    data["H"] = data["Z"] = dict.fromkeys(SPECTRUM, 1.0)
    errors = {}
    for key, value in {
        "one": 1, "one_shuffled": 2, "persistence": 4, "static": 8,
        "free": 8, "free_shuffled": 4, "direct": 2, "direct_shuffled": 3,
        "history": 3, "history_shuffled": 3, "history_static": 5,
    }.items():
        last = "t32" if key.startswith("history") else "t64"
        errors[key] = {"mean": value, last: value}
    data["errors"] = errors
    return data


class MetricsTest(unittest.TestCase):
    def test_anchors(self):
        row = summarize(validation(1))
        self.assertEqual(row["history"]["t32"]["mse_ratio"], 0.6)
        self.assertEqual(row["one"]["mean"]["mse_ratio"], 0.25)
        self.assertEqual(row["direct"]["t64"]["mse_ratio"], 0.25)
        self.assertEqual(row["free"]["mean"]["shuffle_pct"], -50.0)
        self.assertEqual(row["direct"]["mean"]["shuffle_delta"], 1)
        self.assertEqual(row["history"]["mean"]["shuffle_pct"], 0)

    def test_invalid_and_zero(self):
        self.assertIsNone(action_metrics(0, 1, 2)["shuffle_pct"])
        self.assertIsNone(action_metrics(1, 1, 0)["mse_ratio"])
        with self.assertRaises(ValueError):
            action_metrics(float("nan"), 0, 1)
        row = validation(1)
        del row["errors"]["free_shuffled"]["t64"]
        with self.assertRaises(ValueError):
            summarize(row)

    def test_wait_for_matching_epochs(self):
        runs = {w: [summarize(validation(1))] for w in WEIGHTS}
        self.assertEqual(matched_deltas({"0.01": runs["0.01"]}), [])
        runs["0.01"].append(summarize(validation(2)))
        runs["0.10"][0]["H"]["erank_cov"] = 7
        result = matched_deltas(runs)
        self.assertEqual([r["epoch"] for r in result], [1])
        self.assertEqual(result[0]["0.10"]["H"]["erank_cov"], 6)
        runs["0.03"][0]["bn"] = "calibrated"
        with self.assertRaises(ValueError):
            matched_deltas(runs)


if __name__ == "__main__":
    unittest.main()
