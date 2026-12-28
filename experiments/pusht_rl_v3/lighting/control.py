"""Separate held-out starts, same action sampler. Perturb the two visual pathways independently."""

from pathlib import Path
import os, time, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent


def renorm(images):
    dark = (images.astype(np.float32) * 0.6).astype(np.uint8)
    high = np.percentile(dark, 95, axis=(-3, -2, -1), keepdims=True)
    return np.clip(dark.astype(np.float32) * 255 / np.maximum(1, high), 0, 255).astype(np.uint8)


class WithPose(np.ndarray):
    pass


def oracle_worker(pipe):
    # Diagnostic only. The privileged label replaces just the geometric pose, not the RGB.
    import gymnasium as gym
    import vision, simulator

    class Oracle(gym.Wrapper):
        @staticmethod
        def tag(obs, info):
            x, y, a = info["block_pose"]
            px = obs["pixels"].view(WithPose)
            px.exact = np.array(
                [x - vision.D * np.sin(a), y + vision.D * np.cos(a), np.cos(a), np.sin(a)],
                np.float32,
            )
            return dict(obs, pixels=px)

        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            return self.tag(obs, info), info

        def step(self, cmd):
            obs, r, hit, trunc, info = self.env.step(cmd)
            return self.tag(obs, info), r, hit, trunc, info

    make = gym.make
    gym.make = lambda *args, **kwargs: Oracle(make(*args, **kwargs))
    vision.pose = lambda px: px.exact
    simulator.worker(pipe)


def reset_worker(pipe):
    if os.environ["MODE"] == "oracle":
        return oracle_worker(pipe)
    import vision, simulator

    old = vision.pose
    if os.environ["MODE"] in ["pose", "both"]:
        vision.pose = lambda x: old((x.astype(np.float32) * 0.6).astype(np.uint8))
    elif os.environ["MODE"] == "corrected":
        vision.pose = lambda x: old(renorm(x))
    simulator.worker(pipe)


def main():
    import torch, simulator
    from v3model import Policy, Taps
    from direct import UnitNoise
    from learn import rollout, stats

    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    core = Taps("cpu")
    ref = core.encode
    model = Policy("A", 1000, core).eval()
    path = ROOT / "A-1000.pt"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "16e7e5b3971125048e59a8a3004d9c0eed022166e724e55afceb30b1e7f0ab6f"
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["policy"])
    simulator.worker = reset_worker
    for label in ("clean", "both", "pose", "vit", "corrected", "oracle"):
        dest = ROOT / (label + ".json")
        if dest.exists():
            raise FileExistsError("Use a fresh diagnostic folder")
        os.environ["MODE"] = label
        pool = simulator.Pool(4)
        core.encode = (lambda x: ref((x.float() * 0.6).byte())) if label in ("vit", "both") else ref
        if label == "corrected":
            core.encode = lambda x: ref(torch.from_numpy(renorm(x.numpy())))
        rows = []
        try:
            for i in range(0, 100, 25):
                t = time.perf_counter()
                part, _, _ = rollout(
                    pool, core, model, UnitNoise(), np.arange(540000 + i, 540025 + i), 87005 + i
                )
                rows.extend(part)
                print(label, i + 25, round(time.perf_counter() - t, 2), stats(rows), flush=True)
        finally:
            pool.close()
        assert [r["seed"] for r in rows] == list(range(540000, 540100))
        dest.write_text(json.dumps(dict(summary=stats(rows), rows=rows)))


if __name__ == "__main__":
    main()
