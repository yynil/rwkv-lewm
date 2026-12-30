"""CPU regression tests for the paired control experiment."""

import unittest
import torch
import rl_policy as rl


class TestPolicy(unittest.TestCase):
    def test_starts_and_preallocated_streams(self):
        seen = set(range(1000, 1100)) | set(range(73000, 73100))
        for s in (1000, 2000):
            for j in range(1, rl.ITERS + 1):
                x = rl.starts(s, j)
                self.assertEqual(len(set(x)), 8)
                self.assertTrue(seen.isdisjoint(x))
                self.assertTrue(all(x.count(i) == 4 for i in set(x)))
                seen.update(x)
        a, b = rl.draws(1000, 12, "cpu")
        torch.randn(5)
        c, d = rl.draws(1000, 12, "cpu")
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))
        self.assertFalse(torch.equal(a, rl.draws(2000, 12, "cpu")[0]))
        self.assertFalse(torch.equal(a[:, 0], a[:, 1]))

    def test_tail_and_terminal(self):
        count = torch.tensor([0, 1, 4, 8])
        mu = torch.zeros((4, 50, 2), requires_grad=True)
        act = torch.full((4, 8, 2), rl.SIGMA)
        score = rl.logp(act, mu, count)
        torch.testing.assert_close(score, -count.float())
        score.sum().backward()
        self.assertEqual(int((mu.grad != 0).sum()), 26)
        self.assertEqual(int(mu.grad[:, 8:].count_nonzero()), 0)
        a = torch.arange(4 * 8 * 2).reshape(4, 8, 2)
        pad, valid = rl.prefix_target(a, count)
        self.assertEqual(pad.shape, (4, 50, 32))
        torch.testing.assert_close(valid.sum(1), count)
        self.assertTrue((pad[2, 4:, :2] == a[2, 3]).all())
        altered = a.clone()
        altered[2, 4:] += 500
        torch.testing.assert_close(pad, rl.prefix_target(altered, count)[0])

    def test_rewards_and_absorbing_state(self):
        r = rl.rewards(
            torch.tensor([0.5, 0.96, 0.96]),
            torch.tensor([0.0, 0.5, 0.96]),
            torch.tensor([0, 1, 0]),
            torch.tensor([8, 4, 0]),
        )
        self.assertAlmostEqual(float(r.sum()), 1 + 0.25 * 0.96 - 0.05 * 12 / 300, places=6)
        self.assertEqual(float(r[-1]), 0.0)
        mask = torch.tensor([[True, True], [False, True], [False, True]])
        v = torch.tensor([[0.2, 0.2], [9.0, 0.3], [10.0, 0.1]])
        adv, target = rl.gae(torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]), v, mask)
        self.assertEqual(float(target[0, 0]), 1.0)
        self.assertTrue((adv[~mask] == 0).all())
        self.assertAlmostEqual(float(target[-1, 1]), 1.0, places=6)

    def test_counterfactual_group_and_clipping(self):
        adv, flat = rl.grouped(torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]))
        self.assertEqual(flat, 0.5)
        self.assertEqual(float(adv[:4].abs().sum()), 0.0)
        self.assertLess(abs(float(adv.sum())), 1e-6)
        dlog = torch.tensor([2.0, -2.0, 1.0], requires_grad=True)
        loss, stats = rl.objective(
            dlog, torch.tensor([1.0, -1.0, 3.0]), torch.tensor([True, True, False])
        )
        self.assertAlmostEqual(float(loss.detach()), -0.4, places=6)
        self.assertEqual(float(stats[1]), 2.0)
        loss.backward()
        self.assertTrue((dlog.grad == 0).all())

    def test_proxy_ignores_discarded_output(self):
        class Flow:
            def forward(self, a, noise, time):
                return torch.ones_like(a) * time[:, None, None]

        class Net:
            flow = Flow()

            def inputs(self, *_):
                return ()

        v = torch.zeros(rl.BATCH, 1)
        a = torch.zeros(rl.BATCH, 8, 2)
        count = torch.arange(rl.BATCH) % 9
        noise, times = rl.probes(1000, 1, 3, "cpu")
        score = rl.flow_score(Net(), v, v, v, a, count, noise, times)
        torch.testing.assert_close(score, -times.mean(dim=1) * count)


if __name__ == "__main__":
    unittest.main()
