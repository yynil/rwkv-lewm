"""Clean-only linear ridge probes. No policy or backbone optimization."""

from pathlib import Path
import os, sys, json, hashlib
import numpy as np
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parent
import gymnasium as gym
import gym_pusht
from vision import pose, D
from features import Backbone

assert not os.environ["CUDA_VISIBLE_DEVICES"]
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
sys.path.append(str(root / "deps"))
from safetensors.torch import load_file
import timm


def views(im):
    out = {"clean": im, "dark": (im.astype(np.float32) * 0.6).astype(np.uint8)}
    xx = np.arange(96)[None, None, :, None]
    cut = np.random.default_rng(54).integers(26, 71, (len(im), 1, 1, 1))
    mask = 0.5 + 0.5 * np.clip(0.5 + (xx - cut) / 10.0, 0, 1)
    out["shadow"] = (im * mask).astype(np.uint8)
    out["noise"] = np.clip(im + np.random.default_rng(55).normal(0, 25, im.shape), 0, 255).astype(
        np.uint8
    )
    out["dark_corrected"] = np.clip(
        out["dark"].astype(np.float32)
        * 255
        / np.maximum(1, np.percentile(out["dark"], 95, axis=(1, 2, 3), keepdims=True)),
        0,
        255,
    ).astype(np.uint8)
    return out


def err(p, y):
    u = np.linalg.norm(p[:, :2] - y[:, :2], axis=1)
    delta = np.arctan2(p[:, 3], p[:, 2]) - np.arctan2(y[:, 3], y[:, 2])
    a = np.degrees(np.abs(np.angle(np.exp(1j * delta))))
    invalid = np.linalg.norm(p[:, 2:], axis=1) < 1e-6
    return dict(
        xy_med=float(np.median(u)),
        xy_mean=float(u.mean()),
        angle_valid_med=float(np.median(a[~invalid])) if not invalid.all() else None,
        invalid=int(invalid.sum()),
        within_15deg=int(((a <= 15) & ~invalid).sum()),
        within_15px=int((u <= 15).sum()),
    )


def fit(x, y):
    m = x[:768].mean(0)
    a = x[:768] - m
    k = a @ a.T
    scale = np.trace(k) / len(k)
    best = np.inf
    for c in np.logspace(-5, 1, 13):
        w = a.T @ np.linalg.solve(k + c * scale * np.eye(len(k)), y[:768] - y[:768].mean(0))
        diff = ((x[768:] - m) @ w + y[:768].mean(0) - y[768:]) / y[:768].std(0)
        if np.mean(diff**2) < best:
            best = np.mean(diff**2)
            opt = c
    m = x.mean(0)
    a = x - m
    k = a @ a.T
    w = a.T @ np.linalg.solve(k + opt * np.trace(k) / len(k) * np.eye(len(k)), y - y.mean(0))
    return lambda v: (v - m) @ w + y.mean(0)


@torch.inference_mode()
def main():
    torch.manual_seed(7001)
    path = root / "model.safetensors"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"
    )
    d = timm.create_model("deit_tiny_patch16_224", pretrained=False)
    d.load_state_dict(load_file(path), strict=True)
    d.eval()
    core = Backbone("cpu")
    print(
        "params",
        sum(p.numel() for p in d.parameters()) - sum(p.numel() for p in d.head.parameters()),
        sum(p.numel() for p in core.m.encoder.parameters()),
    )
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    raw = []
    truth = []
    for s in range(550000, 551280):
        o, info = env.reset(seed=s)
        x, y, a = info["block_pose"]
        raw.append(o["pixels"])
        truth.append([x - D * np.sin(a), y + D * np.cos(a), np.cos(a), np.sin(a)])
    env.close()
    raw = np.stack(raw)
    y = np.array(truth)
    results = {"pose": {}}
    images = views(raw[1024:])
    for label, img in images.items():
        z = err(np.stack([pose(q) for q in img]), y[1024:])
        print("pose", label, z)
        results["pose"][label] = z
    for name, model in [
        ("JEPA", lambda x: core.m.encoder(x).last_hidden_state),
        ("DeiT", d.forward_features),
    ]:

        def encode(ims):
            store = {}
            for x in torch.from_numpy(ims).split(24):
                x = F.interpolate(
                    x.permute(0, 3, 1, 2).float() / 255,
                    (224, 224),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
                    [0.229, 0.224, 0.225]
                )[None, :, None, None]
                tokens = model(x)
                h = tokens[:, 0]
                dim = int((tokens.shape[1] - 1) ** 0.5)
                grid = F.adaptive_avg_pool2d(
                    tokens[:, 1:].transpose(1, 2).reshape(len(x), 192, dim, dim), (4, 4)
                ).flatten(1)
                q = {"CLS": h, "grid4": grid}
                if name == "JEPA":
                    q["Z"] = F.layer_norm(core.m.projector(h), (192,))
                for k, t in q.items():
                    store.setdefault(k, []).append(t.numpy().astype(float))
            return {k: np.concatenate(v) for k, v in store.items()}

        train = encode(raw[:1024])
        print("encoded", name)
        probes = {k: fit(x, y[:1024]) for k, x in train.items()}
        for label, img in images.items():
            for k, x in encode(img).items():
                res = err(probes[k](x), y[1024:])
                results.setdefault(name + "-" + k, {})[label] = res
                print(name, k, label, round(res["xy_med"], 2), round(res["angle_valid_med"], 2))
        (root / "probe.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
