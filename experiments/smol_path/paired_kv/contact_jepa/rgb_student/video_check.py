"""Held-out video prediction diagnostics. Simulation labels live only in the scorer."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch
from bank import atomic_json, sha
from studio import load, render, cameras, draw
from video_fit import Video, batch
from student import pose_xy


def truth(x):
    u = x[..., 2].cos()
    v = x[..., 2].sin()
    return torch.stack(
        [x[..., 0] - 45 * v, x[..., 1] + 45 * u, u, v, x[..., 3], x[..., 4]], -1
    )


def yaw(x):
    return torch.atan2(x[..., 3], x[..., 2])


def delta(x, y):
    return torch.atan2((x - y).sin(), (x - y).cos()) * (180 / math.pi)


def real(x):
    return pose_xy(x.flatten(0, 1)).reshape(x.shape)


def quality(x, y):
    return dict(
        xy=(x[..., :2] - y[..., :2]).norm(dim=-1).mean(0).tolist(),
        degrees=delta(yaw(x), yaw(y)).abs().mean(0).tolist(),
        puck=(x[..., 4:] - y[..., 4:]).norm(dim=-1).mean(0).tolist(),
    )


@torch.inference_mode()
def held(m, data, appearance=None):
    n = len(data[0])
    out = {}
    torch.manual_seed(55124)

    def add(k, x):
        out.setdefault(k, []).append(x)

    for step, idx in enumerate(torch.arange(n, device="cuda").split(96)):
        from looks import training_styles

        look = (
            training_styles(len(idx), 840000 + step, appearance) if appearance else None
        )
        frames, a, _, _ = batch(data, idx, "moving", style=look)
        p, z, v = m.encode(frames)
        # Compare the same history to commands from another clip.
        alt = a.clone()
        alt[:, 2:] = data[1][(idx + 673) % n, 2:]
        for name, cmd in [("actual", a), ("shuffled", alt)]:
            pred = m.predict(z[:, :3], cmd)
            add(name, real(m.decoder(pred)))
            add(name + "_mse", (pred - z[:, 4:]).square().mean(2))
        add("visual_hold", real(p[:, 2:3]).expand(-1, 3, -1))
        add("visual_hold_mse", (z[:, 2:3] - z[:, 4:]).square().mean(2))
        add("z", z[:, 2])
    q = {k: torch.cat(v) for k, v in out.items()}
    target = truth(data[0][:, [3, 4, 6]])
    initial = truth(data[0][:, 2:3]).expand(-1, 3, -1)
    q["exact_hold"] = initial
    stats = dict(clips=n, latent_std=q["z"].std(0).mean().item())
    true_rot = delta(yaw(target), yaw(initial))
    keep = true_rot.abs() > 1
    stats["turned"] = keep.sum(0).tolist()
    for name in ("actual", "shuffled", "visual_hold", "exact_hold"):
        stats[name] = quality(q[name], target)
        if name + "_mse" in q:
            stats[name]["latent_mse"] = q[name + "_mse"].mean(0).tolist()
        if name in ("actual", "shuffled"):
            change = delta(yaw(q[name]), yaw(q["visual_hold"]))
            stats[name]["direction_accuracy"] = (
                (keep & (change * true_rot > 0)).sum(0) / keep.sum(0)
            ).tolist()
    return stats


def interventions():
    # Identical past, five real futures. Probe simulation never supplies model features.
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    from router import CONTACT, NORMAL

    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    rows = []
    rng = np.random.default_rng(6810)
    for a in np.arange(8) * (math.pi / 4) + 0.123:
        c = complex(*rng.uniform(205, 305, 2))
        u = np.exp(1j * a)
        b = c - 45j * u
        for site, normal in zip(CONTACT, NORMAL, strict=True):
            p = c + site * u
            futures = []
            actions = []
            for h in (0, -24, 12, 24, 40):
                act = p + h * u * normal
                xy = np.array([act.real, act.imag], dtype="f")
                _, info = env.reset(
                    seed=11,
                    # PushT resets the unrotated origin before rotating around its mass center.
                    options={
                        "reset_to_state": [p.real, p.imag, c.real, c.imag - 45, a]
                    },
                )
                start = [*info["block_pose"], *info["pos_agent"]]
                np.testing.assert_allclose(
                    start, [b.real, b.imag, a, p.real, p.imag], atol=1e-4
                )
                for _ in range(4):
                    _, _, done, cut, info = env.step(xy)
                    assert not done and not cut
                actions.append([[p.real, p.imag]] * 2 + [xy] * 4)
                futures.append([*info["block_pose"], *info["pos_agent"]])
            rows.append((start, actions, futures))
    env.close()
    return tuple(
        torch.tensor(np.asarray(q, dtype="f"), device="cuda") for q in zip(*rows)
    )


def structured(model, observations, actions):
    # Reuse the deployed contact representation. No known contact site, surface
    # normal, camera metadata, score, target, or simulator state enters here.
    from router import prepare, DEPTHS
    from bank import LENGTH, xy

    o = observations.cpu().numpy()
    cmd = xy(actions.cpu().numpy())
    last = xy(o[:, -1, :2])
    u = xy(o[:, -1, 2:4])
    hand = xy(o[:, -1, 4:])
    held = np.broadcast_to(cmd[:, 0, :1], o.shape[:2])
    track = np.stack(
        (xy(o[:, :, :2]), xy(o[:, :, 2:4]), xy(o[:, :, 4:]), held), axis=-1
    )
    # Both branches see 3 frames. Repeat the first one for the 4-slot contact model.
    track = np.concatenate((track[:, :1], track), 1)
    x, _, _, basis = prepare(track, np.zeros(len(o), dtype=np.int64))
    x = np.repeat(x[:: len(DEPTHS)], cmd.shape[1], axis=0)
    plan = np.concatenate((cmd[:, :, :1], cmd), 2)
    move = (plan - hand[:, None, None]) * basis[:, None, None].conj() / 40
    a = np.stack((move.real, move.imag), -1).reshape(len(x), -1, 2)
    tensors = [torch.as_tensor(t, device="cuda", dtype=torch.float32) for t in (x, a)]
    out = model(*tensors)[0][:, -1].cpu().numpy().reshape(len(o), -1, 3)
    center = last[:, None] + xy(out) * basis[:, None]
    angle = u[:, None] * np.exp(1j * out[:, :, 2] / LENGTH)
    ans = np.stack([center.real, center.imag, angle.real, angle.imag], -1)
    assert np.isfinite(ans).all()
    return torch.tensor(ans, device="cuda", dtype=torch.float32)


@torch.inference_mode()
def do(m, world, scenes, kind, appearance=None):
    s, cmd, f = scenes
    n = len(s)
    torch.manual_seed(98401)
    u = draw(n)
    outputs = []
    look = None
    if appearance:
        from looks import parameters

        look = parameters(
            draw(n), torch.arange(3, device="cuda")[None].expand(n, -1), appearance
        )
    contact = []
    for i in range(0, n, 80):
        start = s[i : i + 80, None].expand(-1, 3, -1)
        a = cmd[i : i + 80]
        pp = cameras(
            u[i : i + 80],
            torch.arange(-2, 1, device="cuda")[None].expand(len(start), -1),
            kind,
        )
        p, z, _ = m.encode(
            render(start, pp, style=look[i : i + 80] if appearance else None)
        )
        contact.append(structured(world, real(p), a))
        z = z[:, None].expand(-1, 5, -1, -1).flatten(0, 1)
        last = m.predict(z, a.flatten(0, 1))[:, 2]
        outputs.append(pose_xy(m.decoder(last)).view(len(start), 5, 6))
    actual = truth(f)
    return dict(
        video=report(torch.cat(outputs), actual),
        hybrid=report(torch.cat(contact), actual[:, :, :4]),
    )


def report(pred, actual):
    n = len(pred)
    ab = quality(pred, actual)
    if actual.shape[2] == 4:
        del ab["puck"]

    def effects(t):
        return t[:, 2:, :2] - t[:, :1, :2], delta(yaw(t[:, 2:]), yaw(t[:, :1]))

    after, turn = effects(actual)
    est, rot = effects(pred)
    keep = turn.abs() > 1
    assert keep.sum() > 0
    return dict(
        histories=n,
        total_futures=n * 5,
        depth=[0, -24, 12, 24, 40],
        turns_gt_1=int(keep.sum()),
        physical_push_vs_hold_xy=float(after.norm(dim=-1).mean()),
        prediction_push_vs_hold_xy_error=float((after - est).norm(dim=-1).mean()),
        physical_push_vs_hold_turn=float(turn.abs().mean()),
        prediction_push_vs_hold_turn_error=float((rot - turn).abs().mean()),
        turn_sign_accuracy=float((rot[keep] * turn[keep] > 0).float().mean()),
        predicted_withdrawal_xy=float(
            (pred[:, 1, :2] - pred[:, 0, :2]).norm(dim=-1).mean()
        ),
        observed_withdrawal_xy=float(
            (actual[:, 1, :2] - actual[:, 0, :2]).norm(dim=-1).mean()
        ),
        depth_order=float(
            ((est.norm(dim=-1).diff(dim=1) > 0) == (after.norm(dim=-1).diff(dim=1) > 0))
            .float()
            .mean()
        ),
        absolute=ab,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clips", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("world", type=Path)
    p.add_argument("--appearance", choices=["mix", "novel"])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    m = Video().cuda().to(memory_format=torch.channels_last).eval()
    ck = torch.load(a.root / "last.pt", map_location="cpu", weights_only=True)
    assert ck["config"]["clips"] == sha(a.clips)
    m.load_state_dict(ck["model"])
    val = held(m, load(a.clips, True), a.appearance)
    print("video", val, flush=True)
    from fit import ContactWorld

    torch.backends.cuda.matmul.allow_tf32 = False
    world = ContactWorld()
    base = torch.load(
        a.world / "last.pt", map_location="cpu", weights_only=True, mmap=True
    )
    assert base["history"][-1]["step"] == 3543 and base["cfg"]["parent"] is None
    world.load_state_dict(base["model"])
    world.cuda().eval()
    scene = interventions()
    probes = {}
    for name in ("moving", "unseen"):
        probes[name] = do(m, world, scene, name, a.appearance)
        print("probes", name, probes[name], flush=True)
    file = "physics.json" if not a.appearance else ("physics_" + a.appearance + ".json")
    atomic_json(a.root / file, dict(video=val, interventions=probes))
