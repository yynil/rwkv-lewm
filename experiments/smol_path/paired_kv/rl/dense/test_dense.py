"""Run with both the rl and dense directories on PYTHONPATH."""

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rl_policy as rl
import torch
from integrity import measure
from reward import Scale, fit_scale, geometry, potential, score
from traces import save_once
from update import attach_prior, credit, update

SCALE = Scale(100, 100, 1.5, 0.86)


def scene(n, overlap=0.0):
    s = np.zeros((n + 1, 14))
    s[:, :9] = [200, 150, 0, 70, 100, 256, 256, np.pi / 4, overlap]
    return s


def pack(*items):
    return {
        "state": np.concatenate(items),
        "lengths": np.array([len(s) - 1 for s in items]),
        "hit": np.array([s[-1, 8] > 0.95 for s in items]),
    }


def mixed():
    episodes = []
    for n in (1, 8, 9, 24, 293, 300, 300):
        s = scene(n)
        s[:, 8] = np.linspace(0.04, 0.949, n + 1)
        if len(episodes) != 6:
            s[-1, 8] = 0.951
        episodes.append(s)
    return pack(*episodes)


class Dense(unittest.TestCase):
    def test_angle_center_and_surface(self):
        s = scene(1)
        s[0, :8] = [256, 256, 2 * np.pi, 331, 266, 256, 256, 0]
        s[1, :8] = [256, 256, -np.pi + 0.01, 256, 100, 256, 256, np.pi - 0.01]
        gap, dist, theta = geometry(s)
        np.testing.assert_allclose([gap[0], dist[0], theta[0]], 0, atol=1e-12)
        self.assertAlmostEqual(theta[1], 0.02)
        self.assertGreater(gap[1], 0)

    def test_no_free_contact_or_orbit(self):
        loop = scene(300)
        loop[8::16, 3:5] = [200, 135]
        loop[8::16, 8] = 0.9499
        loop[8::16, 2] = np.pi / 4
        out = score(pack(loop, scene(300), scene(300, 0.95)), SCALE)
        r = out["reward"]
        self.assertGreater(r[0, 0], 0)
        self.assertAlmostEqual(r[:2, 0].sum(), 0)
        self.assertTrue((r[:-1, 1:] == 0).all())
        self.assertTrue((r.sum(0) <= 0).all())
        self.assertAlmostEqual(r[:, 0].sum(), r[:, 1].sum())
        self.assertFalse(out["success_event"].any())

    def test_first_crossing_and_partial_interval(self):
        tr = mixed()
        scored = score(tr, SCALE)
        np.testing.assert_array_equal(scored["count"].sum(0), tr["lengths"])
        np.testing.assert_array_equal(scored["count"][-1], [0, 0, 0, 0, 0, 4, 4])
        r = scored["reward"]
        self.assertTrue((r[scored["count"] == 0] == 0).all())
        self.assertTrue((r[:, :-1].sum(0) >= 0.5 - 1e-12).all())
        self.assertAlmostEqual(r[:, -1].sum() + 1, r[:, 0].sum())
        self.assertTrue((r[scored["binary"] == 1] > 0).all())
        tr["state"][12, 8] = 0.97
        with self.assertRaises(ValueError):
            score(tr, SCALE)

    def test_approach_cannot_mask_a_bad_push(self):
        s = scene(300, 0.1)
        s[3:, 3:5] = [200, 135]
        s[5:, 0] -= 1
        s[5:, 8] -= 0.001
        s[10:, 3] += 40
        vals = potential(s, SCALE)
        self.assertLess(score(pack(s), SCALE)["reward"][0, 0], 0)
        np.testing.assert_array_equal(vals[5:, 0], vals[0, 0])
        for k in (2, 4, 5, 7, 15, 128):
            np.testing.assert_array_equal(potential(s[:k], SCALE), vals[:k])

    def test_bad_traces(self):
        for bad in (scene(12), scene(301), scene(300, np.nan), scene(300, 1.1)):
            with self.assertRaises(ValueError):
                score(pack(bad), SCALE)
        s = scene(300)
        s[10:, 7] = 0
        with self.assertRaises(ValueError):
            score(pack(s), SCALE)
        with self.assertRaises(ValueError):
            fit_scale([scene(300)] * 20)

    def test_last_percent_gets_more_resolution(self):
        s = scene(3)
        s[:, 8] = [0.30, 0.31, 0.93, 0.94]
        v = potential(s, SCALE).sum(-1)
        self.assertGreater(v[3] - v[2], v[1] - v[0])
        self.assertLessEqual(v.max(), 0.5)

    def test_gae_and_prediction_gradient(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        data = score(mixed(), SCALE)
        t, n = data["count"].shape
        batch = {
            "count": torch.tensor(data["count"]),
            "reward": torch.tensor(data["binary"]).float(),
            "v": torch.randn(t, n, 1, 960),
            "w": torch.randn(t, n, 2, 192),
            "p": torch.randn(t, n, 2),
        }
        value = rl.Value(clock=True)
        torch.nn.init.normal_(value.head[-1].weight, std=0.015)
        phi, audit = credit(value, batch, data)
        active = batch["count"] > 0
        args = (batch["v"], batch["w"], batch["p"], rl.remaining_budget(batch["count"]))
        raw = value(*args)
        mse = ((raw - torch.tensor(audit["value_target"]))[active] ** 2).mean()
        grad = torch.autograd.grad(mse, list(value.parameters()))
        handle = attach_prior(value, phi)
        try:
            all_values = value(*args)
            per_decision = torch.stack([value(*xs) for xs in zip(*args, strict=True)])
            torch.testing.assert_close(all_values[active], per_decision[active])
            adv, target = rl.gae(batch["reward"], all_values.detach(), active)
            torch.testing.assert_close(adv, torch.tensor(audit["advantage"]), atol=1e-5, rtol=1e-5)
            mse2 = ((per_decision - target)[active] ** 2).mean()
            torch.testing.assert_close(grad, torch.autograd.grad(mse2, list(value.parameters())))
        finally:
            handle.remove()
        torch.testing.assert_close(raw, value(*args))

    def test_immutable_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            save_once(path, hit=np.array([False, True]))
            save_once(path, hit=np.array([False, True]))
            with self.assertRaises(FileExistsError):
                save_once(path, hit=np.ones(2, bool))
            with np.load(path) as rec:
                np.testing.assert_array_equal(rec["hit"], [False, True])

    def test_ledger_precedes_optimization_and_prior_is_removed(self):
        trace = mixed()
        data = score(trace, SCALE)
        t, n = data["count"].shape
        batch = {
            "count": torch.tensor(data["count"]),
            "reward": torch.tensor(data["binary"]).float(),
            "v": torch.zeros(t, n, 1, 960),
            "w": torch.zeros(t, n, 2, 192),
            "p": torch.zeros(t, n, 2),
        }
        value = rl.Value(clock=True)
        args = (batch["v"], batch["w"], batch["p"], rl.remaining_budget(batch["count"]))
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "round.npz"
            save_once(raw, **trace)

            def train(received, _j, _stop):
                self.assertIs(received, batch)
                with np.load(raw.with_suffix(".credit.npz")) as rec:
                    np.testing.assert_array_equal(rec["reward"], data["reward"])
                    np.testing.assert_allclose(value(*args).detach().numpy(), rec["pre_update"])
                raise RuntimeError("interrupted after ledger")

            learner = SimpleNamespace(
                success_only=True,
                flow_ratio=True,
                value=value,
                net=None,
                actor=None,
                seed=1000,
                method="D",
                train=train,
            )
            tr = SimpleNamespace(digest=lambda x: "sha", saved_state=lambda x: None)
            with (
                patch("update.record_batch", return_value=(batch, {}, trace, raw)),
                self.assertRaisesRegex(RuntimeError, "interrupted after ledger"),
            ):
                update(learner, None, 1, tmp, SCALE, tr, lambda: None, None, None, None)
            self.assertTrue((value(*args) == 0).all())

    def test_safety_receipt_survives_weights_only_reload(self):
        trace = mixed()
        stats = measure(trace, score(trace, SCALE))
        self.assertIs(type(stats["max_imbalance"]), float)
        self.assertEqual(stats["peak90"], 7)
        self.assertEqual(stats["converted"], 6)
        self.assertEqual(stats["false_win"], 0)
        self.assertEqual(stats["bad_pose"], 0)
        buf = io.BytesIO()
        torch.save({"safety": stats}, buf)
        buf.seek(0)
        self.assertEqual(torch.load(buf, weights_only=True)["safety"], stats)

    def test_cannot_update_if_archive_failed(self):
        value = SimpleNamespace(clock=True)
        learner = SimpleNamespace(
            success_only=True,
            flow_ratio=True,
            value=value,
            net=None,
            actor=None,
            seed=1000,
            method="D",
        )
        tr = SimpleNamespace(digest=lambda x: "sha", saved_state=lambda x: None)
        with (
            patch("update.record_batch", side_effect=OSError("archive unavailable")),
            self.assertRaises(OSError),
        ):
            update(learner, None, 1, None, SCALE, tr, None, None, None, None)


if __name__ == "__main__":
    unittest.main()
