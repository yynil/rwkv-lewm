"""RGB JEPA-based action scoring. Geometry is used by the planner, never fed to the predictor."""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
from bank import sha, atomic_json, LENGTH
from router import CONTACT, NORMAL, GOAL, DEPTHS, clip, ContactPolicy


def load_net(path):
    import torch
    from video_fit import Video

    params = torch.load(path, map_location="cpu", weights_only=True)["model"]
    if "gate.0.weight" in params:
        from multi import Stereo

        m = Stereo()
    else:
        m = Video()
    m.load_state_dict(params)
    m.requires_grad_(False)
    return m.cuda().eval().to(memory_format=torch.channels_last)


def predict(m, z, commands):
    # Commands are 2 historic + 4 proposed absolute XY coordinates.
    import torch
    from student import pose_xy

    n, k = commands.shape[:2]
    a = torch.as_tensor(
        np.stack([commands.real, commands.imag], -1), device="cuda", dtype=torch.float32
    )
    zz = z[:, None].expand(-1, k, -1, -1).flatten(0, 1)
    latent = m.predict(zz, a.flatten(0, 1))
    decoded = pose_xy(m.decoder(latent.flatten(0, 1))).view(n, k, 3, 6)
    current = pose_xy(m.decoder(z[:, 2]))
    c, u = decoded[..., :2], decoded[..., 2:4]
    v = current[:, None, None, 2:4]
    angle = torch.atan2(v[..., 0] * u[..., 1] - v[..., 1] * u[..., 0], (u * v).sum(-1))
    return (
        torch.cat((c - current[:, None, None, :2], angle[..., None] * LENGTH), -1)
        .cpu()
        .numpy()
    )


def queries(path, dst):
    # Offline: only render the reference starts. Never simulate outcomes to build this table.
    import torch
    from studio import render, draw, cameras

    torch.set_num_threads(1)
    torch.manual_seed(6070)
    net = load_net(path)
    rng = np.random.default_rng(8906)
    rows = []
    for angle in np.arange(16) * np.pi / 8 + 0.31:
        rot = np.exp(1j * angle)
        center = complex(*rng.uniform(177, 328, 2))
        origin = center - 45j * rot
        start = center + rot * CONTACT
        scene = np.array(
            [[origin.real, origin.imag, angle, p.real, p.imag] for p in start],
            dtype="f",
        )
        x = torch.as_tensor(scene, device="cuda")
        views = cameras(
            draw(len(start)), torch.zeros(len(start), device="cuda"), "train"
        )[:, 0]
        rgb = render(x, views)
        z = net.encoder(rgb)[1][:, None].expand(-1, 3, -1)
        target = start[:, None] + rot * NORMAL[:, None] * np.array(
            [0.0, 12.0, 24.0, 40.0]
        )
        cmd = np.broadcast_to(start[:, None, None], (len(start), 4, 6)).copy()
        cmd[:, :, 2:] = target[:, :, None]
        response = predict(net, z, cmd)
        delta = response[:, 1:] - response[:, :1]
        rel = (delta[..., 0] + 1j * delta[..., 1]) / rot
        rows.append(np.stack([rel.real, rel.imag, delta[..., 2]], -1))
    table = np.mean(rows, axis=0)
    assert table.shape == (76, 3, 3, 3) and np.isfinite(table).all()
    with open(dst / "query.partial", "wb") as f:
        np.save(f, table)
    os.replace(dst / "query.partial", dst / "effect.npy")
    atomic_json(
        dst / "query.json",
        dict(
            model=sha(path),
            effect=sha(dst / "effect.npy"),
            poses=len(rows),
            sites=len(start),
            horizons=[1, 2, 4],
        ),
    )


def choose(m, histories, indices):
    import torch

    z = torch.stack([torch.stack([k[0] for k in h]) for h in histories])
    cur = np.array([h[-1][1:] for h in histories])
    c, u, p, _, theta = cur.T
    ix = np.array(indices)
    target = clip(
        c[:, None] + u[:, None] * (CONTACT[ix, None] + NORMAL[ix, None] * DEPTHS)
    )
    issued = np.array([[h[-3][4], h[-2][4]] for h in histories])
    old = np.array([h[-2][3] for h in histories])
    first = clip(
        p[:, None] + 2.7 * (target - p[:, None]) - 0.35 * (issued[:, 1:] - old[:, None])
    )
    actions = np.broadcast_to(target[:, :, None], (*target.shape, 6)).copy()
    actions[:, :, :2] = issued[:, None]
    actions[:, :, 2] = first
    pred = predict(m, z, actions)
    err = GOAL - c
    want = np.stack([err.real, err.imag, theta.real * LENGTH], -1)
    cost = np.square(pred - want[:, None, None]).sum(-1).mean(-1)
    assert np.isfinite(cost).all()
    return first[np.arange(len(first)), cost.argmin(1)]


def serve(pipe, path, folder):
    assert "cv2" not in sys.modules
    sys.modules["cv2"] = None
    os.environ.pop("PUSHT_STUDIO", None)
    import torch
    from student import pose_xy
    from studio import library

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = load_net(path)
    desc = json.loads((folder / "query.json").read_text())
    assert desc["model"] == sha(path) and desc["effect"] == sha(folder / "effect.npy")
    response = np.load(folder / "effect.npy")
    assert response.shape == (76, 3, 3, 3) and np.isfinite(response).all()
    mode = os.environ.get("RGB_PLANNER", "online")
    if mode == "shuffle":
        # Change only the pairing between contact sites and predicted effects.
        response = response[np.random.default_rng(4006).permutation(len(response))]
    average = response.mean((1, 2))
    length = np.linalg.norm(average, axis=-1)
    table = (
        average / np.maximum(length[:, None], 1e-7),
        np.clip(
            length / np.maximum(1e-7, np.linalg.norm(average[:, :2], axis=1)), 1.0, 2.0
        ),
    )
    assert mode in ("online", "late", "table", "shuffle")
    pipe.send(("ready", sha(path)))
    with torch.inference_mode():
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            ids, rgb = msg
            if ids is None:
                policies = [ContactPolicy(table) for _ in range(rgb)]
                past = [[] for _ in policies]
                continue
            assert rgb.dtype == np.uint8 and rgb.shape in (
                (len(ids), 96, 96, 3),
                (len(ids), 2, 96, 96, 3),
            )
            data = torch.from_numpy(rgb).cuda()
            if rgb.ndim == 5:
                obs, z, _, _, _ = m.views(data)
            else:
                obs, z, _, _ = m.encoder(data)
            poses = pose_xy(obs).cpu().numpy()
            assert np.isfinite(poses).all()
            cmd = np.empty((len(ids), 2), np.float32)
            batch = {}
            for i, k in enumerate(ids):
                c, u, a = map(lambda x: complex(*x), poses[i].reshape(3, 2))
                u = u / abs(u) if abs(u) > 0.01 else 1 + 0j
                agent = policies[k]
                cmd[i] = agent.act((c, u, a))
                t = agent.trace
                if not past[k]:
                    past[k] = [(z[i], c, u, a, a, 0)] * 2
                past[k] = past[k][-2:] + [(z[i], c, u, a, 0j, t["theta"])]
                if t["state"] == "push" and (
                    mode == "online" or (mode in ("late", "shuffle") and t["e"] >= 9.0)
                ):
                    batch[i] = t["k"]
            if batch:
                choices = choose(m, [past[ids[i]] for i in batch], list(batch.values()))
                for i, q in zip(batch, choices, strict=True):
                    cmd[i] = [q.real, q.imag]
                    policies[ids[i]].issued = q
            for i, k in enumerate(ids):
                h = past[k][-1]
                past[k][-1] = (*h[:4], complex(*cmd[i]), h[-1])
            assert library.cache_info().currsize == 0
            assert all(
                sys.modules.get(k) is None
                for k in ("gym_pusht", "fit", "expert", "cv2", "rails", "teacher")
            )
            pipe.send((cmd, poses))
    pipe.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--first", type=int, default=49000000)
    p.add_argument("--modes", nargs="+", default=["stock", "video_moving", "video_mix"])
    p.add_argument("--build", action="store_true")
    p.add_argument(
        "--planner", choices=["online", "late", "table", "shuffle"], default="online"
    )
    args = p.parse_args()
    os.environ["RGB_PLANNER"] = args.planner
    args.world = args.root
    args.encoder = args.root / "last.pt"
    if args.build:
        queries(args.encoder, args.world)
    else:
        import eval_rgb

        eval_rgb.serve = serve
        eval_rgb.evaluate(args)
