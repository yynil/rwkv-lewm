"""Matched commands and opposite physical turns. The only changing input is RGB."""

import argparse
from pathlib import Path
import numpy as np
import torch
from bank import atomic_json
from studio import cameras, render, draw
from looks import parameters
from jeplan import load_net, predict


def simulate(n, seed):
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    rng = np.random.default_rng(seed)
    histories = []
    while len(histories) < n:
        a = rng.uniform(-np.pi, np.pi)
        u = np.exp(1j * a)
        p = complex(*rng.uniform(170, 342, 2))
        distance = rng.uniform(16, 51)
        depth = rng.uniform(9, 38)
        move = p + 1j * u * depth
        cmd = np.array([[move.real, move.imag], [p.real, p.imag]], dtype="f")
        ss = []
        turns = []
        futures = []
        valid = True
        for side in rng.permutation([-1, 1]):
            center = p + u * (60j + side * distance)
            possible = []
            angles = []
            for q in cmd:
                _, info = env.reset(
                    seed=11,
                    options=dict(
                        reset_to_state=[
                            p.real,
                            p.imag,
                            center.real,
                            center.imag - 45,
                            a,
                        ]
                    ),
                )
                start = [*info["block_pose"], *info["pos_agent"]]
                assert abs(info["block_pose"][2] - a) < 1.0e-6
                for _ in range(4):
                    _, _, done, cut, info = env.step(q)
                    if done or cut:
                        valid = False
                        break
                angles.append(info["block_pose"][2])
                possible.append([*info["block_pose"], *info["pos_agent"]])
            ss.append(start)
            turns.append(np.angle(np.exp(1j * (angles[0] - angles[1]))) * 180 / np.pi)
            futures.append(possible)
        if valid and min(abs(np.asarray(turns))) > 1.0 and turns[0] * turns[1] < 0:
            actions = np.broadcast_to(cmd[:, None], (2, 6, 2)).copy()
            actions[:, :2] = cmd[1]
            histories.append((ss, actions, turns, futures))
    env.close()
    return [
        torch.as_tensor(np.asarray(v, dtype="f"), device="cuda")
        for v in zip(*histories)
    ]


def observations(states, kind, second=False):
    n = len(states)
    torch.manual_seed(12051)
    ts = torch.arange(-2, 1, device="cuda")[None].expand(n, 3)
    eye, look = draw(n), draw(n)
    c = cameras(draw(n) if second else eye, ts, "moving")
    style = None
    if kind != "clean":
        style = parameters(look, ts, kind)[:, None].expand(-1, 2, -1, -1)
    x = render(
        states[:, :, None].expand(-1, -1, 3, -1),
        c[:, None].expand(-1, 2, -1, -1),
        style=style,
    )
    return x


def measure(deg, true):
    sign = (deg * true) > 0
    return dict(
        n_pairs=len(true),
        sign=float(sign.float().mean()),
        both=float(sign.all(-1).float().mean()),
        opposite=float(((deg[:, 0] * deg[:, 1]) < 0).float().mean()),
        error=float((true - deg).abs().mean()),
        swap_sign=float(((deg.flip(1) * true) > 0).float().mean()),
    )


@torch.no_grad()
def main(base, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    s, cmd, t, _ = simulate(512, 90471)
    assert torch.equal(s[:, 0, 3:], s[:, 1, 3:])
    for name, folder in (
        ("original", base),
        ("ordinary", out / "ordinary" / "last.pt"),
        ("direct", out / "direct" / "last.pt"),
        ("regroup", out / "regroup" / "last.pt"),
        ("multi", out / "multi" / "last.pt"),
        ("dual", out / "multi" / "last.pt"),
        ("wide", out / "wide" / "last.pt"),
    ):
        m = load_net(folder)
        result = {}
        for kind in ("clean", "mix", "novel"):
            rgb = observations(s, kind)
            if name in ("dual", "wide"):
                pair = torch.stack((rgb, observations(s, kind, True)), dim=3)
                z = torch.cat(
                    [m.views(x)[1] for x in pair.flatten(0, 2).split(192)]
                ).view(len(s) * 2, 3, -1)
            else:
                z = torch.cat([m.encode(x)[1] for x in rgb.flatten(0, 1).split(128)])
            a = cmd[:, None].expand(-1, 2, -1, -1, -1).flatten(0, 1)
            forecast = predict(
                m, z, a.cpu().numpy()[:, :, :, 0] + 1j * a.cpu().numpy()[:, :, :, 1]
            )
            pred = (
                torch.tensor(forecast[:, :, 2, 2], device="cuda")
                / np.sqrt(3000.0)
                * 180
                / np.pi
            )
            deg = (pred[:, 0] - pred[:, 1]).view(-1, 2)
            result[kind] = measure(deg, t)
            # Reusing one side's RGB for both members removes all information about which side is being pushed.
            assert float((((deg[:, :1] * t) > 0).float().mean())) == 0.5
            print(name, kind, result[kind], flush=True)
        atomic_json(out / (name + "_twins.json"), result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "out"):
        p.add_argument(k, type=Path)
    main(**vars(p.parse_args()))
