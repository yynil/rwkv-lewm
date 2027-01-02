"""Paired action interventions under the same sensor nuisance stream."""

import argparse
from pathlib import Path
import math
import numpy as np
import torch
from camera_focus import capture, settings, MODES
from twins import simulate, measure
from jeplan import load_net, predict
from bank import atomic_json, LENGTH, sha


def angles(m, x, commands):
    z = torch.cat([m.encoder(rgb)[1] for rgb in x.flatten(0, 1).split(384)]).view(
        len(x), 3, 192
    )
    y = np.concatenate(
        [
            predict(m, c, q)
            for c, q in zip(
                z.split(192),
                [commands[i : i + 192] for i in range(0, len(z), 192)],
                strict=True,
            )
        ]
    )
    return torch.as_tensor(
        (y[:, 0, 2, 2] - y[:, 1, 2, 2]) / LENGTH * 180 / math.pi, device="cuda"
    )


@torch.no_grad()
def run(base, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    seed = 683114
    states, cmd, actual, _ = simulate(512, seed)
    poses = states[:, :, None].expand(-1, 2, 3, -1).flatten(0, 1)
    commands = cmd[:, None].expand(-1, 2, -1, -1, -1).flatten(0, 1).cpu().numpy()
    commands = commands[..., 0] + 1j * commands[..., 1]
    agents = {"before": base, "sharp": out / "sharp", "focus": out / "focus"}
    nets = {k: load_net(folder / "last.pt") for k, folder in agents.items()}
    results = dict(
        seed=seed,
        pairs=len(states),
        models={k: sha(v / "last.pt") for k, v in agents.items()},
        modes={},
    )
    for name in MODES:
        cams = settings(
            69200000, 512, name, torch.arange(-2, 1, device="cuda")
        ).repeat_interleave(2, 0)
        x = capture(poses, cams)
        results["modes"][name] = {}
        for k, m in nets.items():
            pred = angles(m, x, commands).view(512, 2)
            v = measure(pred, actual)
            v["correct_pairs"] = int(((pred * actual) > 0).all(1).sum())
            results["modes"][name][k] = v
        print(
            name,
            [
                (v["correct_pairs"], round(v["error"], 2))
                for v in results["modes"][name].values()
            ],
            flush=True,
        )
    atomic_json(out / "contacts.json", results)
    # Use the first pair with both contact responses >=12 degrees and upright crossbar.
    i = int(
        torch.where((actual.abs().amin(1) >= 12) & (states[:, 0, 2].abs() < 0.32))[0][0]
    )
    demo = dict(index=i, truth=actual[i].tolist(), commands=cmd[i, 0, 2].tolist())
    for name in ["clear", "near", "far", "missed", "combined"]:
        camera = settings(69200000 + i, 1, name, torch.arange(-2, 109, device="cuda"))[
            0
        ]
        x = capture(
            states[i, :, None].expand(2, len(camera), 5), camera[None].expand(2, -1, -1)
        )
        histories = torch.stack([x[:, j : j + 109] for j in range(3)], 2).flatten(0, 1)
        c = commands[2 * i : 2 * i + 2].repeat(109, axis=0)
        predictions = {
            k: angles(m, histories, c).view(2, -1).tolist() for k, m in nets.items()
        }
        demo[name] = predictions
        np.save(out / ("example-" + name + ".npy"), x[:, 2:].cpu().numpy())
        print(
            name,
            [[round(np.min(v), 1), round(np.max(v), 1)] for v in predictions["focus"]],
            flush=True,
        )
    atomic_json(out / "example.json", demo)
    print("example", i, demo["truth"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
