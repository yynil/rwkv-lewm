"""CPU-only regression tests for masking and short SFT runs."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch import nn

from sft_alignment import learning_rate, masked_velocity_loss, match_initial_precision


class TestSFT(unittest.TestCase):
    def test_valid_mean_and_gradient(self):
        valid = torch.arange(50)[None, :] < torch.tensor([50, 8])[:, None]
        y = torch.ones(2, 50, 32, requires_grad=True)
        target = torch.zeros_like(y)
        target[..., 2:] = 900
        target[~valid] = 500
        loss = masked_velocity_loss(y, target, valid, 2)
        self.assertEqual(loss.item(), 1.0)
        loss.backward()
        expected = torch.zeros_like(y)
        expected[..., :2] = valid.unsqueeze(-1).float() / 58
        torch.testing.assert_close(y.grad, expected)
        self.assertEqual(masked_velocity_loss(y, target, ~valid & valid, 2).item(), 0)
        with self.assertRaises(ValueError):
            masked_velocity_loss(y, target, valid.float(), 2)

    def test_step_schedule(self):
        c = SimpleNamespace(
            scheduler_decay_steps=30000,
            scheduler_warmup_steps=1000,
            optimizer_lr=1.0e-4,
            scheduler_decay_lr=2.5e-6,
        )
        self.assertAlmostEqual(learning_rate(c, 0, 1250), c.optimizer_lr / 42, places=15)
        self.assertAlmostEqual(learning_rate(c, 40, 1250), c.optimizer_lr * 41 / 42, places=15)
        cosine = 0.5 * (1 + math.cos(math.pi * 41 / 1250))
        delta = c.optimizer_lr - c.scheduler_decay_lr
        self.assertAlmostEqual(
            learning_rate(c, 41, 1250), c.scheduler_decay_lr + delta * cosine, places=15
        )
        self.assertAlmostEqual(learning_rate(c, 0, 31000), c.optimizer_lr / 1001, places=15)
        self.assertAlmostEqual(learning_rate(c, 31000, 31000), c.scheduler_decay_lr, places=15)

    def test_restore_only_unmodified_weights(self):
        params = nn.ParameterList(nn.Parameter(torch.ones(1)) for _ in range(155))
        original = {
            "model." + name: torch.ones(1, dtype=torch.bfloat16 if i < 129 else torch.float32)
            for i, name in enumerate(params.state_dict())
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.safetensors"
            save_file(original, path)
            with torch.no_grad():
                params[-1].fill_(2)
            with self.assertRaisesRegex(ValueError, "changed tensor"):
                match_initial_precision(params, path)
            self.assertEqual(params[0].dtype, torch.float32)
            self.assertEqual(params[-1].item(), 2)
            with torch.no_grad():
                params[-1].fill_(1)
            match_initial_precision(params, path)
            self.assertEqual(sum(x.dtype == torch.bfloat16 for x in params), 129)
            self.assertTrue(all(x.requires_grad for x in params))


if __name__ == "__main__":
    unittest.main()
