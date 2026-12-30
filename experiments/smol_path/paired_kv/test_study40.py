"""Continuation schedule, checkpoint boundaries and independent starts on CPU."""

import unittest

import torch

import study20
import study40
from execute_eight import run
from test_execute_eight import Actor, Pool


class TestContinuation(unittest.TestCase):
    def test_rate(self):
        lr = [study40.rate(None, i, 40000) for i in range(20000, 40000)]
        self.assertAlmostEqual(lr[0], 2.535e-6, places=15)
        self.assertEqual(lr[499], 2e-5)
        self.assertEqual(lr[-1], 2.5e-6)
        self.assertTrue(all(a < b for a, b in zip(lr[:499], lr[1:500])))
        self.assertTrue(all(a > b for a, b in zip(lr[499:], lr[500:])))
        for i in (19999, 40000):
            with self.assertRaises(ValueError):
                study40.rate(None, i, 40000)

    def test_replay_order(self):
        torch.set_num_threads(1)
        for seed in (1000, 2000):
            old = study20.sample_order(seed)
            new = study20.sample_order(seed, 40000)
            self.assertTrue(torch.equal(old, new[:20000]))
            self.assertFalse(torch.equal(old, new[20000:]))
            # The 25th shuffled pass is cut by update 20,000.
            for x in new.flatten().split(study20.N):
                self.assertEqual(len(x), x.unique().numel())
        checkpoints = study20.epoch_steps(40000) - study20.epoch_steps()
        self.assertEqual((min(checkpoints), len(checkpoints)), (20040, 25))
        self.assertTrue(checkpoints.union(study40.MILESTONES) <= study20.boundaries(40000))
        self.assertEqual(study20.boundaries(), {i for i in study20.boundaries(40000) if i <= 20000})

    def test_reserved(self):
        first = study40.NEW_START
        signatures = []
        for hybrid in (False, True):
            torch.manual_seed(first)
            rows = []
            draws = []
            for i in range(0, 100, 10):
                r = run(Pool(), Actor(hybrid), first + i, stream="study", first=first)
                rows.extend(r["rows"])
                draws.append(r["first_noise_sha"])
            self.assertEqual([row["seed"] for row in rows], list(range(first, first + 100)))
            signatures.append(draws)
        self.assertEqual(*signatures)
        self.assertEqual(len(set(signatures[0])), 10)
        for begin, start in ((first, 1000), (1000, first), (1050, 1050), (first + 1, first)):
            with self.assertRaises(ValueError):
                run(Pool(), Actor(False), begin, stream="study", first=start)


if __name__ == "__main__":
    unittest.main()
