"""Check the RGB boundary and the real LeRobot rollout path."""

import os
import unittest
from importlib.util import find_spec

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

HAS_LEROBOT = find_spec("lerobot") is not None


@unittest.skipUnless(HAS_LEROBOT, "Install the optional LeRobot environment")
class BridgeTests(unittest.TestCase):
    def setUp(self):
        import torch
        from lerobot.utils.constants import OBS_IMAGE

        from lerobot_policy import RulePolicy, processors
        from test_expert import frame

        self.torch = torch
        self.key = OBS_IMAGE
        self.rgb = np.stack([frame(36), frame(-150), frame(170)])
        self.images = torch.from_numpy(self.rgb).permute(0, 3, 1, 2).float() / 255
        self.policy = RulePolicy()
        self.pre, self.post = processors()

    def test_pixels_round_trip_and_no_weights(self):
        from lerobot_policy import decode_rgb

        np.testing.assert_array_equal(self.rgb, decode_rgb(self.images))
        self.assertEqual(0, sum(p.numel() for p in self.policy.parameters()))
        self.assertEqual(len(self.policy.state_dict()), 0)
        for bad in (
            self.images[:, :, 1:],
            self.images.double(),
            self.images + 1e-4,
            self.images * np.nan,
        ):
            with self.assertRaises(ValueError):
                decode_rgb(bad)

    def test_other_inputs_are_unavailable(self):
        base = {self.key: self.images}
        extra = dict(base, task=["different goal"] * 3, coverage=1.0, seed=42)
        extra["observation.state"] = self.torch.full((3, 2), float("nan"))
        with self.assertRaises(ValueError):
            self.policy.select_action(extra)
        filtered = self.pre(extra)
        self.assertEqual(set(filtered), {self.key})
        got = self.post(self.policy.select_action(filtered))
        self.policy.reset()
        self.assertTrue(self.torch.equal(got, self.policy.select_action(base)))

    def test_history_is_per_slot_and_reset(self):
        from expert import Rules

        refs = [Rules() for _ in range(3)]
        for i in range(5):
            frames = np.roll(self.rgb, i, axis=2)
            obs = self.torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
            commands = self.policy.predict_action_chunk({self.key: obs})
            self.assertEqual(tuple(commands.shape), (3, 1, 2))
            np.testing.assert_array_equal(
                commands[:, 0].numpy(),
                np.stack([p.act(f) for p, f in zip(refs, frames, strict=True)]),
            )
        with self.assertRaises(ValueError):
            self.policy.select_action({self.key: self.images[:1]})
        self.policy.reset()
        np.testing.assert_array_equal(
            self.policy.select_action({self.key: self.images[:1]})[0].numpy(),
            Rules().act(self.rgb[0]),
        )

    def test_real_vector_batches_match_serial(self):
        from run_lerobot import evaluate_shard

        batch, _ = evaluate_shard((38010, 4, 2, False, None))
        serial, _ = evaluate_shard((38010, 4, 1, False, None))
        self.assertEqual([x["seed"] for x in batch], list(range(38010, 38014)))
        for a, b in zip(batch, serial, strict=True):
            for field in ("success", "steps", "actions_sha256", "rgb_sha256"):
                self.assertEqual(a[field], b[field])
        self.assertTrue(all(x["success"] for x in batch))


if __name__ == "__main__":
    unittest.main()
