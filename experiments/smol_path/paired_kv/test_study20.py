"""CPU checks for the study schedule, input ordering and checkpoint boundaries."""

import unittest
import sys
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from study20 import BATCH, N, TOTAL, EVAL, JOBS, boundaries, epoch_steps, sample_order, evidence

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sft_alignment import learning_rate


class TestStudy(unittest.TestCase):
    def test_schedule(self):
        c = SimpleNamespace(
            scheduler_decay_steps=20000,
            scheduler_warmup_steps=1000,
            optimizer_lr=1e-4,
            scheduler_decay_lr=2.5e-6,
        )
        for i in range(TOTAL):
            if i < 1000:
                expected = 1 / 1001 if not i else (1 / 1001 - 1) * (1 - i / 1000) + 1
            else:
                expected = (1 - 0.025) * 0.5 * (1 + math.cos(math.pi * i / 20000)) + 0.025
            self.assertAlmostEqual(learning_rate(c, i, TOTAL), 1e-4 * expected, places=14)

    def test_input_order(self):
        torch.set_num_threads(1)
        orders = [sample_order(seed) for _, seed in JOBS]
        self.assertTrue(torch.equal(orders[0], orders[1]))
        self.assertTrue(torch.equal(orders[2], orders[3]))
        self.assertFalse(torch.equal(orders[0], orders[2]))
        for x in orders[::2]:
            self.assertEqual(x.shape, (TOTAL, BATCH))
            for segment in x.flatten().split(N):
                self.assertEqual(segment.unique().numel(), segment.numel())
                self.assertTrue((segment >= 0).all() and (segment < N).all())

    def test_batch_evidence(self):
        x = torch.arange(BATCH)

        def key(a):
            return evidence("aa" * 32, *a)

        original = [x, [x + 1], [x + 2], [x > 5]]
        for i in range(4):
            changed = original.copy()
            changed[i] = x.flip(0) if i == 0 else [original[i][0].flip(0)]
            self.assertNotEqual(key(original), key(changed))

    def test_save_positions(self):
        self.assertEqual(len(epoch_steps()), 24)
        self.assertEqual(min(epoch_steps()), 802)
        self.assertEqual(EVAL, (5000, 10000, 15000, 20000))
        self.assertTrue(epoch_steps().union(EVAL) <= boundaries())
        for i in epoch_steps():
            self.assertLess((i - 1) * BATCH // N, i * BATCH // N)


if __name__ == "__main__":
    unittest.main()
