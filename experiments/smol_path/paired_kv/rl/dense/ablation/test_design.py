"""Small adversarial checks, with no hardware or private trajectories required."""

import unittest

import numpy as np
from checks import agree
from design import NAMES, check_pairs, check_ref, spec_for, verify_credit
from timing import outcome, period, refresh


class DesignTests(unittest.TestCase):
    def test_idle_and_contact(self):
        # The controller has no simulator inputs beyond the image and pusher xy.
        rgb = np.full((5, 96, 96, 3), 255, np.uint8)
        rgb[:4, 40:55, 40:55] = [143, 163, 184]
        rgb[1, :1, :32] = [144, 238, 144]
        rgb[2, :1, :70] = [144, 238, 144]
        xy = np.array([[38 * 512 / 96, 48 * 512 / 96]] * 5)
        xy[3] = 0.0
        np.testing.assert_array_equal(period(rgb, xy), [2, 4, 8, 8, 8])
        active = np.array([True] * 4 + [False])
        last = np.zeros(5, dtype=int)
        for t, expected in ((1, []), (2, [0]), (4, [0, 1]), (6, []), (8, [0, 1, 2, 3])):
            where = np.flatnonzero(refresh(t, active, last, rgb, xy, True))
            self.assertEqual(where.tolist(), expected)
        self.assertFalse(refresh(2, active, last, rgb, xy, False).any())
        last = np.array([6, 4, 0, 0, 0])
        np.testing.assert_array_equal(refresh(8, active, last, rgb, xy, True), active)
        xy[0] = 0
        self.assertFalse(refresh(8, active, last, rgb, xy, True)[0])

    def test_stall_is_on_environment_clock(self):
        s = np.zeros((301, 14))
        s[276:, 8] = 0.9
        for k in (2, 4, 8):
            r = outcome(s, False, np.arange(300) % k == 0)
            self.assertTrue(r["stall24"] and r["opportunity"])
            self.assertEqual(r["calls"], len(range(0, 300, k)))
        s[276, 8] = 0.89
        self.assertFalse(outcome(s, False, np.arange(300) % 8 == 0)["opportunity"])
        s[276, 8] = 0.9
        s[290, 2] = 1e-3  # unchanged coverage with intermediate rotation is not a stall
        self.assertFalse(outcome(s, False, np.arange(300) % 8 == 0)["stall24"])
        s[290, 2] = 0
        s[290, 8] = 0.89
        r = outcome(s, False, np.arange(300) % 8 == 0)
        self.assertTrue(r["slip"] and not r["stall24"])

    def test_first_hit(self):
        s = np.zeros((5, 14))
        s[4, 8] = 0.95
        mask = np.array([True, False, False, False])
        with self.assertRaises(ValueError):
            outcome(s, True, mask)
        s[4, 8] = 0.951
        r = outcome(s, True, mask)
        self.assertTrue(r["reach90"] and r["opportunity"] and not r["stall24"])
        s[3, 8] = 0.951
        with self.assertRaises(ValueError):
            outcome(s, True, mask)

    def test_reject_incomplete(self):
        done = {
            "strict_pairs": True,
            "iterations": 96,
            "episodes": 2000,
            "archives": 384,
            "train_episodes": 12288,
            "completed": NAMES,
        }
        check_ref(done)
        for k in done:
            with self.assertRaises(ValueError):
                check_ref({a: b for a, b in done.items() if a != k})
        for k, v in (
            ("archives", 383),
            ("strict_pairs", False),
            ("completed", NAMES[:-1]),
            ("episodes", 1999),
        ):
            with self.assertRaises(ValueError):
                check_ref(dict(done, **{k: v}))

    def test_reject_stream_drift(self):
        spec = {
            "gae_lambda": 0.95,
            "reward": "sft_potential_v2",
            "gamma": 1,
            "interval": 8,
            "iterations": 96,
            "batch": 32,
            "parent_step": 40000,
            "plan": 50,
            "horizon": 300,
            "passes": 2,
            "code": "old",
        }
        for arm, lam in (("g80", 0.8), ("g50", 0.5)):
            trial = spec_for(spec, "new", arm)
            self.assertEqual(trial["gae_lambda"], lam)
            self.assertEqual({k for k in spec if spec[k] != trial[k]}, {"code", "gae_lambda"})
        with self.assertRaises(AssertionError):
            spec_for(dict(spec, interval=4), "new", "g80")
        block = {
            "start_sha": "a",
            "first_noise_sha": "b",
            "first_plan_sha": "c",
            "base_stream": "d",
        }
        a = {"sha": "p", "rows": [{"seed": 1}], "blocks": [block]}
        agree(a, a, True)
        for key in block:
            with self.assertRaises(AssertionError):
                agree(a, dict(a, blocks=[dict(block, **{key: "bad"})]), True)
        with self.assertRaises(AssertionError):
            agree(a, dict(a, rows=[{"seed": 2}]))
        ref = {
            "step": 1,
            "stream": 1,
            "common_draws": 2,
            "jitter": 3,
            "normalized": 4,
            "sample": 5,
            "commands": 6,
            "decisions": 7,
            "rewards": 8,
        }
        for key in ref:
            with self.assertRaises(AssertionError):
                check_pairs([dict(ref, **{key: 0})], [ref] * 96)

    def test_credit_replay(self):
        rng = np.random.default_rng(10)
        count = np.tile(np.array([[8], [8], [2], [0]]), (1, 32))
        v, r = rng.normal(size=(2, 4, 32))
        phi = rng.random((4, 32))
        for lam in (0.95, 0.8, 0.5):
            delta = r[:3] - v[:3]
            delta[:-1] += v[1:3]
            sums = np.stack([sum(delta[j] * lam ** (j - i) for j in range(i, 3)) for i in range(3)])
            norm = np.vstack([(sums - sums.mean()) / sums.std(), np.zeros(32)])
            a = {
                "count": count,
                "pre_update": v + phi,
                "baseline": phi,
                "reward": r,
                "advantage": norm,
                "value_target": np.vstack([sums + v[:3], np.zeros(32)]),
            }
            self.assertLess(verify_credit(a, lam), 1e-10)
            with self.assertRaises(AssertionError):
                verify_credit(a, 0.7)


if __name__ == "__main__":
    unittest.main()
