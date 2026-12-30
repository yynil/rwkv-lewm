"""CPU tests for execution, common random draws, state and paired statistics."""
import unittest

import numpy as np
import torch

from action_periods import (
    PERIODS, SEEDS, PeriodActor, comparisons, contrast, replay_check, validate_rows,
)


class Actor:
    mask_world = False

    def reset(self, n, intervene, seed):
        self.n = n
        self.gen = torch.Generator().manual_seed(seed)
        self.draws = {}
        self.steps = 0
        self.observations = []

    def act(self, rgb, pos, t):
        self.observations.append(self.steps)
        if t % 50 == 0:
            self.draws[self.steps] = torch.randn(self.n, 50, 32, generator=self.gen)
            self.plan = np.zeros((self.n, 50, 2))
            self.plan[:, :, 0] = self.steps
            self.plan[:, :, 1] = np.arange(50)
        return self.plan[:, t % 50:t % 50 + 5]

    def advance(self, delta, alive):
        self.steps += delta.shape[1]


def run(k):
    a = Actor()
    policy = PeriodActor(a, k) if k else a
    policy.reset(3, False, 87005)
    commands = []
    for t in range(0, 300, 5):
        u = policy.act(np.zeros((3, 2, 2, 3)), np.zeros((3, 2)), t)
        commands.append(u)
        policy.advance(u, np.ones(3, dtype=bool))
    return a, np.concatenate(commands, axis=1)


def rows(wins):
    return [dict(seed=s, success=s in wins, steps=1 if s in wins else 300,
                 coverage=.96 if s in wins else .2, outside=0) for s in SEEDS]


class TestExecution(unittest.TestCase):
    def test_plan_and_state_clocks(self):
        for k in PERIODS:
            a, u = run(k)
            self.assertEqual(a.observations, list(range(0, 300, 5)))
            self.assertEqual(list(a.draws), list(range(0, 300, k)))
            for row in u:
                np.testing.assert_array_equal(row[:, 0], np.arange(300) // k * k)
                np.testing.assert_array_equal(row[:, 1], np.arange(300) % k)
        np.testing.assert_array_equal(run(50)[1], run(None)[1])

    def test_noise_matches_by_time(self):
        ref, _ = run(5)
        for k in (None, *PERIODS):
            a, _ = run(k)
            for t, draw in a.draws.items():
                self.assertTrue(torch.equal(draw, ref.draws[t]))
        self.assertEqual(len({x.numpy().tobytes() for x in ref.draws.values()}), 60)

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            PeriodActor(Actor(), 20)
        p = PeriodActor(Actor(), 5)
        p.reset(3, False, 87005)
        with self.assertRaises(ValueError):
            p.act(None, None, 5)

    def test_pairing(self):
        a = rows({1002, 1012, 1055})
        b = rows({1002, 1045})
        r = contrast(a, b)
        self.assertEqual((r["only_a"], r["only_b"], r["success_pp"]), (2, 1, 1))
        self.assertAlmostEqual(r["peak_coverage_pp"], .76)
        self.assertEqual(replay_check(a, b)["different_successes"], 3)
        self.assertEqual(contrast(a, a)["mcnemar_two_sided"], 1)
        with self.assertRaises(ValueError):
            contrast(a, b[::-1])
        with self.assertRaises(ValueError):
            comparisons({("ppo", 50): a})
        b[2]["coverage"] = .95
        with self.assertRaises(ValueError):
            validate_rows(b)

    def test_complete_grid(self):
        grid = {(s, k): rows({1000}) for k in PERIODS for s in ("sft", "ppo")}
        result = comparisons(grid)
        self.assertEqual(len(result), 10)
        self.assertTrue(all(r["coverage_paired_95_pp"] == [0, 0] for r in result.values()))


if __name__ == "__main__":
    unittest.main()
