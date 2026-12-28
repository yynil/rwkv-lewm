"""Estimate puck XY from frozen PushT ViT CLS, proprioception and commanded goal on push-v3."""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from control import CK, Features, N, load, save
from world import ROOT, TEST, TRAIN, budget, create, reset, write

TASK = "push-v3"
OUT = ROOT / "results"
CACHE = OUT / "camera-corpus.npz"
FIT = CK / "camera.pt"


@torch.no_grad()
def encode(enc, frames):
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    return enc(x).float()


@torch.no_grad()
def fit(enc, w):
    if not CACHE.exists():
        start = time.monotonic()
        frames = []
        z = []
        states = []
        source = np.load(OUT / f"{TASK}-demo.npz")
        i = 0
        for j, seed in enumerate(TRAIN):
            s = reset(w, seed)
            n = source["lengths"][j]
            for t in range(n):
                np.testing.assert_allclose(s[:7], source["obs"][i, :7], rtol=0, atol=2e-5)
                if t % 4 == 0:
                    frames.append(w.render().copy())
                    states.append(s.copy())
                    if len(frames) == 16:
                        z.append(encode(enc, frames).numpy())
                        frames = []
                if t < n - 1:
                    s = w._env.step(source["prev"][i + 1])[0]
                i += 1
            if j % 8 == 7:
                print("encoded", j + 1, len(states), round(time.monotonic() - start, 1))
        if frames:
            z.append(encode(enc, frames).numpy())
        with CACHE.with_suffix(".tmp").open("wb") as f:
            np.savez(f, h=np.concatenate(z), s=states, seeds=TRAIN)
        os.replace(CACHE.with_suffix(".tmp"), CACHE)
    data = np.load(CACHE)
    assert np.array_equal(data["seeds"], TRAIN)
    h = torch.from_numpy(data["h"]).float()
    s = torch.from_numpy(data["s"]).float()
    obs = torch.cat([s[:, :4], s[:, -3:]], 1)
    y = s[:, 4:6] - s[:, :2]
    hm, hs = h.mean(0), h.std(0).clamp_min(0.0001)
    sm, ss = obs.mean(0), obs.std(0).clamp_min(0.01)
    x = torch.cat([(h - hm) / hs / 192**0.5, 0.28 * (obs - sm) / ss], 1)
    k = torch.cdist(x.double(), x.double()).square()
    kernel = (-k * 0.8).exp() + (-k * 0.17).exp()
    wgt = torch.linalg.solve(kernel + 0.001 * torch.eye(len(x)), y.double())
    save(FIT, dict(hm=hm, hs=hs, sm=sm, ss=ss, x=x, w=wgt.float(), table=float(s[:, 6].median())))
    print("fit", len(x))


@torch.inference_mode()
def run():
    enc = torch.jit.load(str(CK / "encoder.ts"), map_location="cpu").eval()
    env = create(TASK)
    try:
        fit(enc, env)
        p = torch.load(FIT, weights_only=True, map_location="cpu")
        core = Features(TASK)
        head = load(TASK, N)
        results = []
        path = OUT / "camera.json"
        if path.exists():
            results = __import__("json").loads(path.read_text())
        for j, seed in enumerate(TEST):
            if j < len(results):
                assert results[j]["seed"] == seed
                continue
            obs, _ = env.reset(seed=seed)
            # Goal is provided at episode start. No ground-truth object coordinates go to the controller.
            goal = env._env._target_pos.copy()
            prev = np.zeros(4, "f")
            core.reset()
            rgb = []
            err = []
            actions = []
            rew = []
            for t in range(budget(TASK)):
                if j == 0:
                    rgb.append(obs["pixels"])
                hand = obs["agent_pos"]
                h = encode(enc, [obs["pixels"]])
                cmd = torch.as_tensor(np.r_[hand, goal], dtype=torch.float32)[None]
                x = torch.cat(
                    [(h - p["hm"]) / p["hs"] / 192**0.5, 0.28 * (cmd - p["sm"]) / p["ss"]], 1
                )
                d = (x - p["x"]).square().sum(1)
                offset = ((-0.8 * d).exp() + (-0.17 * d).exp()) @ p["w"]
                state = np.zeros(39, "f")
                state[:4] = hand
                state[-3:] = goal
                state[4:6] = hand[:2] + offset.numpy()
                state[6] = p["table"]
                a = head(core(state[None], prev[None]))[0].numpy()
                # Log position error only after action selection.
                err.append(float(np.linalg.norm(state[4:6] - env._env._get_obs()[4:6])))
                obs, r, done, cut, info = env.step(a)
                actions.append(a.copy())
                rew.append(float(r))
                prev = a
                if done or cut:
                    break
            if j == 0:
                rgb.append(obs["pixels"])
                np.savez(
                    ROOT / "frames" / f"{TASK}-{seed}-vision.npz",
                    rgb=rgb,
                    success=bool(info["is_success"]),
                    actions=actions,
                    rewards=rew,
                )
            results.append(
                dict(
                    seed=seed,
                    success=bool(info["is_success"]),
                    steps=t + 1,
                    avg_xy_m=float(np.mean(err)),
                    initial_xy_m=err[0],
                )
            )
            print("test", len(results), results[-1])
            write(path, results)
    finally:
        env.close()


if __name__ == "__main__":
    run()
