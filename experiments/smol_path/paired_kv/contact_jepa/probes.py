"""One batched, goal-free counterfactual query. Simulation is an isolated scorer only."""

from pathlib import Path
import time
import argparse
import numpy as np
import expert
from bank import PAST, FUTURE, LENGTH, anchor, contact, atomic_json, sha

CONTACT, NORMAL = expert.contacts()
STRENGTH = np.array([12.0, 24.0, 40.0])


def questions():
    site, n, g = contact(CONTACT)
    np.testing.assert_allclose(site, CONTACT)
    np.testing.assert_allclose(n, NORMAL)
    init = anchor(site, n, g)
    x = np.zeros((len(init), len(STRENGTH), PAST + 1, 11), np.float32)
    x[:, :, :, :6] = init[:, None, None, :]
    a = np.zeros((len(init), len(STRENGTH), PAST + FUTURE, 2), np.float32)
    a[:, :, PAST:, 0] = STRENGTH[None, :, None] / 40
    return x.reshape(-1, PAST + 1, 11), a.reshape(-1, PAST + FUTURE, 2)


def body(pred):
    # Convert contact normal/tangent displacements to object coordinates.
    v = pred.copy()
    t = (v[..., 0] + 1j * v[..., 1]) * NORMAL[:, None, None]
    v[..., 0] = t.real
    v[..., 1] = t.imag
    return v


def query(root):
    import torch
    from fit import ContactWorld

    ck = torch.load(root / "last.pt", map_location="cpu", mmap=True, weights_only=True)
    world = ContactWorld()
    world.load_state_dict(ck["model"], strict=True)
    world.cuda().eval()
    x, a = [torch.tensor(z, device="cuda") for z in questions()]
    with torch.no_grad():
        for _ in range(3):
            world(x, a)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            y = world(x, a)[0]
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 50
        pred = (
            y.cpu()
            .numpy()
            .reshape(len(CONTACT), len(STRENGTH), FUTURE, 3)
            .astype(float)
        )
        assert np.isfinite(pred).all()
        # A shortened prefix and the full query must agree on the observable prefix.
        mask = a.clone()
        mask[:, PAST + 1 :] = 0
        torch.testing.assert_close(
            y[:, 0], world(x, mask)[0][:, 0], atol=2e-4, rtol=1e-4
        )
    np.save(root / "responses.npy", body(pred))
    stats = dict(
        epoch=ck["history"][-1]["epoch"],
        step=ck["history"][-1]["step"],
        probes=len(x),
        parallel_ms=dt,
        mean_normal=pred[..., 0].mean((0, 1)).tolist(),
        min_normal=pred[..., 0].min((0, 1)).tolist(),
        responses=sha(root / "responses.npy"),
    )
    atomic_json(root / "query.json", stats)
    print(stats)


def simulate():
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    assert env.spec.max_episode_steps == 300
    centre = 256 + 256j
    all_rows = []
    for k, (p, n) in enumerate(zip(CONTACT, NORMAL, strict=True)):
        for depth in STRENGTH:
            start = centre + p
            cmd = start + depth * n
            _, info = env.reset(
                seed=0,
                options=dict(reset_to_state=[start.real, start.imag, 256, 211, 0]),
            )
            np.testing.assert_allclose(info["block_pose"], [256, 211, 0])
            rows = []
            for _ in range(FUTURE):
                _, _, done, cut, info = env.step(
                    np.array([cmd.real, cmd.imag], dtype=np.float32)
                )
                assert not done and not cut
                x, y, angle = info["block_pose"]
                dc = x + 1j * y + 45j * np.exp(1j * angle) - centre
                rows.append([dc.real, dc.imag, LENGTH * angle])
            all_rows.append(rows)
    env.close()
    return np.asarray(all_rows).reshape(len(CONTACT), len(STRENGTH), FUTURE, 3)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)


def score(root):
    pred = np.load(root / "responses.npy")
    obs = simulate()
    d = pred - obs
    # Independent directions in SE(2) displacement coordinates, never input to the world.
    errs = np.random.default_rng(81).standard_normal((3, 512))
    errs /= np.linalg.norm(errs, axis=0)

    def rank(v):
        effect = unit(v.mean((1, 2))) @ errs
        s = (effect[None, :, :] < effect[:, None, :]).sum(1) + 0.5 * (
            effect[None, :, :] == effect[:, None, :]
        ).sum(1)
        s -= s.mean(0)
        return s / np.linalg.norm(s, axis=0)

    rho = (rank(pred) * rank(obs)).sum(0)
    turned = np.abs(obs[..., 2]) > np.pi / 180 * LENGTH
    acc = ((pred[..., 2] * obs[..., 2] > 0) & turned).sum((0, 1)) / turned.sum((0, 1))
    stat = dict(
        sites=len(obs),
        probes=len(obs) * len(STRENGTH),
        turning_examples=turned.sum((0, 1)).tolist(),
        xy_mae=np.linalg.norm(d[..., :2], axis=-1).mean((0, 1)).tolist(),
        deg_mae=(np.abs(d[..., 2]).mean((0, 1)) / LENGTH * 180 / np.pi).tolist(),
        yaw_sign=acc.tolist(),
        spearman_mean=rho.mean(),
        spearman_p05=np.quantile(rho, 0.05),
    )
    atomic_json(root / "counterfactual.json", stat)
    print(stat)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["query", "score"])
    args = p.parse_args()
    (query if args.mode == "query" else score)(args.root)
