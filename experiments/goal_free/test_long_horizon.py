"""Run on CPU with the dependencies of test_prefix.py."""

import copy
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from epoch_runtime import EpochWriter, Replay, atomic_save
from grid_prefetch import host_batch

import torch
from torch import nn
from rwkv_lewm.modules import LeWMActionEncoder

import prefix_jepa as direct
from long_horizon import extend, prefix_loss, windows


class LongTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a CUDA device")
    def test_replay(self):
        model = nn.Identity().eval()
        value = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8)
        state = ((value / 2, value * 0),)
        actions = value[None] + torch.arange(128, device="cuda")[:, None, None]

        def predict(model, z, layers, u):
            h, prev = layers[0]
            memory = (h + z) * 0.5
            return model(memory + u - prev), ((memory, u.clone()),)

        replay = Replay(
            model, value, state, actions[0], predict=predict, flat=lambda layers: layers[0]
        )
        for controls in (actions, actions.roll(1, 1)):
            z, layers = value, state
            replay.reset(z, layers)
            actual, expected = [], []
            for u in controls:
                z, layers = predict(model, z, layers, u)
                expected.append(z)
                actual.append(replay.step(u).clone())
            torch.testing.assert_close(torch.stack(actual), torch.stack(expected), rtol=0, atol=0)
            torch.testing.assert_close(replay.state, layers, rtol=0, atol=0)

    def test_epoch_writer(self):
        def verify(path, step):
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["step"], step)
            self.assertEqual(saved["opt"]["moment"].item(), step)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.pt"
            state = {"step": 45, "opt": {"moment": torch.tensor([45.0])}}
            with EpochWriter(path, verify) as writer:
                writer.submit(state)
                state["step"] = 90
                state["opt"]["moment"].add_(45)
                self.assertEqual(writer.poll(wait=True), 45)
                writer.submit(state)
            self.assertEqual(writer.saved, 90)
            with patch("epoch_runtime.torch.save", side_effect=OSError("test write error")):
                with self.assertRaises(OSError):
                    atomic_save(path, state)
            verify(path, 90)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            with self.assertRaisesRegex(RuntimeError, "verification failed"):

                def reject(path, step):
                    raise RuntimeError("verification failed")

                with EpochWriter(path, reject) as writer:
                    writer.submit(state)
            self.assertIsNone(writer.saved)

    def test_full_windows(self):
        rows = [dict(length=n) for n in (127, 128, 129, 256, 350)]
        self.assertEqual(windows(rows, 0), [(1, 0), (2, 0), (3, 0), (3, 128), (4, 0), (4, 128)])
        self.assertEqual(windows(rows, 1), windows(rows, 1))
        for i, j in windows(rows, 1):
            self.assertTrue(0 <= j <= rows[i]["length"] - 128)

    def test_time_major_grid(self):
        spec = {"grid": [16, 768]}
        with tempfile.TemporaryDirectory() as tmp:
            rows = []

            def path(source):
                return Path(tmp) / (str(source) + ".pt")

            for j in range(2):
                row = dict(source=j, identity=str(j), length=130)
                grid = (
                    torch.arange(131).reshape(-1, 1, 1).expand(-1, 16, 768).to(torch.bfloat16) + j
                )
                actions = torch.arange(130).reshape(-1, 1).expand(-1, 18).float() + j
                torch.save(dict(row, spec=spec, grid=grid, actions=actions), path(j))
                rows.append(row)
            x, a = host_batch(
                rows,
                [(1, 2), (0, 0)],
                torch.ones(18),
                torch.full((18,), 2.0),
                path,
                spec,
                pin=False,
            )
            self.assertEqual(x.shape, (258, 16, 768))
            self.assertEqual(a.shape, (128, 2, 18))
            self.assertEqual(x[:4, 0, 0].tolist(), [3.0, 0.0, 4.0, 1.0])
            self.assertEqual(x[-2:, 0, 0].tolist(), [131.0, 128.0])
            self.assertEqual(a[0, :, 0].tolist(), [1.0, -0.5])
            with self.assertRaises(AssertionError):
                host_batch(rows, [(0, 3)], torch.zeros(18), torch.ones(18), path, spec, pin=False)

    def test_head(self):
        torch.manual_seed(10)
        model = nn.Module()
        model.action_encoder = LeWMActionEncoder(18, 192)
        model.prefix = direct.PrefixHead()
        optimizer = torch.optim.AdamW(model.parameters())
        z = torch.randn(2, 129, 192, requires_grad=True)
        y = torch.randn(2, 128, 192, requires_grad=True)
        u = torch.randn(2, 128, 18, requires_grad=True)

        def query(x):
            return direct.query(model, z[:, 0], y[:, 0], x)

        query(u[:, :64]).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        saved = copy.deepcopy(optimizer.state[model.prefix.pos])
        expected = query(u[:, :64]).detach()
        extend(model, optimizer)
        torch.testing.assert_close(query(u[:, :64]), expected, rtol=0, atol=0)
        for key in ("exp_avg", "exp_avg_sq"):
            v = optimizer.state[model.prefix.pos][key]
            self.assertTrue(torch.equal(v[:, :64], saved[key]))
            self.assertEqual(v[:, 64:].count_nonzero(), 0)
        a = u.detach().clone()
        a[:, 64:] += 1
        torch.testing.assert_close(query(a)[:, :64], query(u)[:, :64], rtol=0, atol=0)
        z.grad = y.grad = u.grad = None
        prefix_loss(model, z, u, y, {}, True).backward()
        for g in (
            z.grad[:, -1],
            y.grad[:, 63],
            u.grad[:, 0],
            u.grad[:, -1],
            model.prefix.pos.grad[:, 64:],
        ):
            self.assertGreater(g.norm(), 0)
        optimizer.step()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
