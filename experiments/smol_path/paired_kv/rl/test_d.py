"""CPU invariants for binary PushT credit and flow scoring with a detached critic."""

import unittest
from types import SimpleNamespace
import numpy as np
from collect import collect
from unittest.mock import patch

import torch
from torch import nn

import rl_policy as rl
from rl_train import config


class TestSuccess(unittest.TestCase):
    def test_reward_and_clock(self):
        counts = torch.tensor([[1, 8, 8], [0, 5, 8], [0, 0, 4]])
        hits = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        r = rl.success_rewards(hits, counts)
        torch.testing.assert_close(r.sum(0), torch.tensor([1.0, 1.0, 0.0]))
        budget = rl.remaining_budget(counts)
        torch.testing.assert_close(budget[0], torch.ones(3, 1))
        self.assertAlmostEqual(float(budget[1, 1]), 292 / 300, places=6)
        for t, b, val in ((2, 0, 1), (0, 1, 1), (2, 2, 0.1)):
            invalid = hits.float().clone()
            invalid[t, b] = val
            with self.assertRaises(AssertionError):
                rl.success_rewards(invalid, counts)

    def test_terminal_returns_and_calibration(self):
        mask = torch.tensor([[1, 1, 1], [0, 1, 1], [0, 1, 1]], dtype=torch.bool)
        value = torch.tensor([[0.0, 0.5, 0.4], [100.0, 0.5, 0.2], [100.0, 0.5, 0.1]])
        r = torch.tensor([[1.0, 0, 0], [0.0, 0, 0], [0.0, 1, 0]])
        adv, target = rl.gae(r, value, mask)
        self.assertEqual(float(target[0, 0]), 1)
        self.assertAlmostEqual(float(target[0, 1]), 0.5 + 0.5 * 0.95**2, places=6)
        self.assertEqual(float(target[2, 2]), 0)
        self.assertTrue((adv[~mask] == 0).all())
        pred = r.sum(0).expand_as(value)
        m = rl.calibration(pred, r, mask)
        self.assertEqual(m["brier"], 0)
        self.assertEqual(sum(x[0] for x in m["bins"]), 7)

    def test_repeat_changes_only_jitter(self):
        a = rl.draws(1000, 1, "cpu")
        b = rl.draws(1000, 1, "cpu", repeat=True)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertFalse(torch.equal(a[1], b[1]))
        for method, seed in rl.D_JOBS:
            spec = config(seed, method, "parent", "code")
            self.assertEqual((spec["score"], spec["advantage"]), ("flow_matching", "GAE"))
            self.assertEqual(spec["reward"], "terminal_success_only")
            self.assertEqual(spec["alternate_jitter"], method == "Drep")

    def test_collection_with_timeouts_and_early_hits(self):
        n = rl.BATCH
        ends = np.array([1, 8, 293, 300] * (n // 4))
        success = np.arange(n) % 4 != 3

        class Pool:
            now = 0

            def call(self, key, _):
                if key == "step":
                    self.now += 1
                hit = (ends == self.now) & success
                overlap = np.where(hit, 0.951, 0.95)
                flags = np.stack([ends >= self.now, hit, overlap, np.zeros(n), ends <= self.now], 1)
                return (
                    np.zeros((n, 1)),
                    np.zeros((n, 2)),
                    None,
                    None,
                    None,
                    np.zeros((n, 1, 2)),
                    flags,
                ), None

        actor = SimpleNamespace(
            pm=torch.zeros(2),
            ps=1.0,
            ad=1.0,
            am=1.0,
            front=lambda x: x,
            net=SimpleNamespace(eval=lambda: None, plan=lambda v, w, p, e: e[:, :, :2]),
            reset=lambda *_: None,
            world=SimpleNamespace(encode=lambda x: (None, x), step=lambda *_: (None, None)),
            query=lambda x, _: x,
        )

        def sample(method):
            return collect(
                Pool(),
                actor,
                1000,
                2,
                lambda: None,
                lambda *_: "digest",
                lambda *_: None,
                lambda _: {},
                method=method,
            )

        for name in rl.SUCCESS_METHODS:
            batch, meta = sample(name)
            self.assertEqual(meta["mean_return"], 0.75)
            self.assertEqual(batch["reward"].shape, (38, 32))
            np.testing.assert_array_equal(batch["count"].sum(0).numpy(), ends)
            np.testing.assert_array_equal(batch["reward"].sum(0).numpy(), success.astype(float))
            self.assertTrue(batch["reward"][0, :2].all())
            self.assertEqual(batch["reward"][36, 2], 1)
        old, _ = sample("FPO")
        self.assertGreater(old["reward"][:, 3].sum().item(), 0)

    def test_two_pass_update(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.25))

            @property
            def flow(self):
                return self

            def inputs(self, *args):
                return ()

            def forward(self, a, noise, time):
                return (a - self.weight).square()

        t, n = 2, rl.BATCH
        obj = rl.Learner.__new__(rl.Learner)
        obj.net, obj.value = Model(), rl.Value(clock=True)
        obj.seed, obj.flow_ratio, obj.success_only = 1000, True, True
        obj.opt = torch.optim.AdamW([*obj.net.parameters(), *obj.value.parameters()], lr=1e-4)

        def step():
            grad = obj.net.weight.grad.abs().clone()
            self.assertGreater(float(grad), 0)
            self.assertGreater(float(obj.value.head[-1].weight.grad.norm()), 0)
            obj.value_grad = obj.value.head[-1].weight.grad.norm()
            obj.opt.step()
            return grad

        obj.optimize = step
        batch = dict(
            v=torch.randn(t, n, 1, 960),
            w=torch.randn(t, n, 2, 192),
            p=torch.randn(t, n, 2),
            eps=torch.randn(t, n, 50, 32),
            act=torch.zeros(t, n, 8, 2),
            count=torch.full((t, n), 8),
            reward=torch.zeros(t, n),
            mu=torch.zeros(t, n, 8, 2),
        )
        batch["reward"][-1, ::2] = 1
        batch["act"][:, ::2] = 1
        with (
            patch.object(rl, "logp", side_effect=AssertionError),
            patch.object(rl, "grouped", side_effect=AssertionError),
        ):
            result = obj.train(batch, 1, lambda: None)
        self.assertEqual(result["epochs"][0]["max_abs_log"], 0)
        self.assertGreater(float(obj.net.weight.detach()), 0.25)
        self.assertEqual(result["critic"]["brier"], 0.5)
        v = batch["v"].requires_grad_()
        obj.value(v, batch["w"], batch["p"], rl.remaining_budget(batch["count"])).sum().backward()
        self.assertIsNone(v.grad)


if __name__ == "__main__":
    unittest.main()
