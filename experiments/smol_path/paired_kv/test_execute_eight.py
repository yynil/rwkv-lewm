"""Check the two rollout schedules without running an environment or GPU."""

from types import SimpleNamespace
import unittest
import numpy as np
import torch
from execute_eight import run


class Pool:
    def call(self, op, items):
        n = len(items)
        d = np.zeros((n, 8, 2), dtype=np.float32)
        metadata = np.zeros((n, 5))
        if op == "reset":
            self.t = 0
        else:
            width = items.shape[1]
            assert width <= 8 and self.t + width <= 300
            # Plans are indexed by the actual observation clock. Using a stale
            # prefix or committing an unexecuted suffix breaks the assertion.
            times = np.arange(self.t, self.t + width)
            assert (items == times[None, :, None]).all()
            d[:, :width] = times[None, :, None]
            self.t += width
            metadata[:, 0] = width
            metadata[:, 2] = 0.95
            metadata[:, 4] = self.t == 300
        return [np.full((n, 1), self.t), np.zeros((n, 2)), None, None, None, d, metadata], []


class Actor:
    def __init__(self, hybrid):
        self.net = SimpleNamespace(hybrid=hybrid, plan=self.plan)
        self.world = SimpleNamespace(encode=lambda v: (None, v), step=self.step)
        self.pm = self.am = torch.zeros(2)
        self.ps = self.ad = torch.ones(2)
        self.queries = []

    def reset(self, n, intervene, seed):
        self.gen = torch.Generator().manual_seed(seed)

    def front(self, x):
        return x

    def step(self, z, state, delta):
        t = int(z[0, 0])
        assert (delta == torch.arange(t, t + 5)[None, :, None]).all()
        assert (state is None and t < 5) or state == t
        return None, t + 5

    def query(self, z, state):
        self.queries.append((int(z[0, 0]), state))
        return z

    def plan(self, v, w, p, noise):
        return (v[:, None] + torch.arange(50)[None, :, None]).expand(-1, -1, 2).float()


class TestEight(unittest.TestCase):
    def test_history_and_reset(self):
        for stream in ("study", "paired"):
            signatures = []
            for hybrid, reset in ((False, False), (True, False), (True, True)):
                torch.manual_seed(1000)
                actor = Actor(hybrid)
                result = run(Pool(), actor, 1000, stream=stream, reset=reset)
                self.assertEqual(result["calls"], 38)
                self.assertEqual(len(result["rows"]), 10 if stream == "study" else 25)
                self.assertTrue(all(x["steps"] == 300 and not x["success"] for x in result["rows"]))
                signatures.append((result["first_plan_sha"], result["first_noise_sha"]))
                if hybrid:
                    self.assertEqual(
                        actor.queries,
                        [(t, None if reset or t == 0 else t) for t in range(0, 300, 8)],
                    )
            self.assertEqual(len(set(signatures)), 1)


if __name__ == "__main__":
    unittest.main()
