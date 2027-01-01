"""Private-snapshot GPU analysis for the seed-1000 D jitter stream. Read-only.

Requires the pinned KV trainer on PYTHONPATH and the credit_audit module.
Prints aggregates. No optimizer, checkpoint saves or production hooks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import models
import paired_train as tr
import replay
import rl_state
from observations import Batches
from replay_update import reconstruct

VERSION = "f6ed86fa53f23f6515a1a9ecc5908461d288c273cb1774915e3537bbeb707175"


def read(path):
    return json.loads(path.read_bytes())


@torch.no_grad()
def load_fit(actor, arm, fresh, parent):
    folder = fresh / "rl6" / arm / "D-1000"
    fit = torch.load(folder / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    spec = read(folder / "spec.json")
    assert fit["spec"] == spec and fit["step"] == 96 and spec["code"] == VERSION
    assert spec["seed"] == 1000 and spec["parent_sha"] == parent and spec["cell"] == arm
    assert rl_state.fingerprint(fit, tr.digest) == fit["fingerprint"]
    assert all(x["step"].item() == 192 for x in fit["optimizer"]["state"].values())
    for k, p in actor.net.parameters_for_sft().items():
        p.copy_(fit["master"][k])
    assert (
        tr.digest(tr.saved_state(actor.net))
        == fit["sha"]
        == read(folder / "eval-00096.json")["sha"]
    )


def build(fresh):
    if not __debug__:
        raise RuntimeError("Enable assertions for the audit")
    tr.torch = torch
    torch.manual_seed(1000)
    torch.set_float32_matmul_precision("high")
    world = models.q.World()
    actor = models.SimulatorActor(world, models.front.Front())
    actor.net = models.create(world)["Hybrid"].eval()
    ck = torch.load(
        fresh / "study2/Hybrid-1000/step-40000.pt", weights_only=True, map_location="cpu", mmap=True
    )
    assert all(v == ck["spec"][k] for k, v in world.spec.items())
    params = actor.net.parameters_for_sft()
    assert list(params) == list(ck["model"])
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(ck["model"][k])
    assert tr.digest(tr.saved_state(actor.net)) == ck["sha"]
    source = fresh / "rl6/D/training/D-1000/round-00001.npz"
    ref = read(fresh / "rl6/D/D-1000/curve.json")[0]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == ref["trajectory_sha"]
    with np.load(source, allow_pickle=False) as trace:
        assert str(trace["policy_sha"]) == ck["sha"]
        b = reconstruct(actor, dict(trace))
    for arm in "BC":
        first = read(fresh / "rl6" / arm / "D-1000/curve.json")[0]
        assert all(
            first[k] == ref[k]
            for k in (
                "common_draws",
                "commands",
                "jitter",
                "sample",
                "normalized",
                "decisions",
                "rewards",
            )
        )
    path = fresh / "kv1/taps.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == replay.TAPS
    demos = Batches(
        models.q.getdemo(),
        torch.load(path, weights_only=True, map_location="cpu", mmap=True)["taps"],
        torch.cuda.current_device(),
    )
    return actor, demos, b, ck["sha"]


def split_online(actor, demo, b):
    """Recompute the two disjoint terms of the *same* B loss. Keep denominator and weights."""
    net = actor.net
    data, acts, lens = replay.current_features(b)
    wins = b["reward"].sum(0).bool()
    ds, ts = replay.scheduled_draws(net, 1000, 1, 0, "cuda")
    mask8 = torch.arange(50, device="cuda") < 8
    parts = torch.zeros((2, 2, 2), device="cuda", dtype=torch.float64)
    px = torch.zeros((2, 2), device="cuda", dtype=torch.float64)
    named = net.parameters_for_sft()

    def clear():
        net.zero_grad(set_to_none=True)

    def save():
        return torch.cat([p.grad.detach().float().reshape(-1) for p in named.values()])

    with torch.no_grad():
        mu = b["mu"].transpose(0, 1).reshape_as(acts)

        for k, (s, v, w, p) in enumerate(data):
            plan = net.plan(v, w, p, b["eps"][k])
            clean, mask = replay.windows(mu, lens, s)
            for j, a in enumerate((clean, plan)):
                raw = net.flow.forward(
                    *net.inputs(v, w, p), F.pad(a, (0, 30)), noise=ds[k], time=ts[k]
                )[:, :, :2]
                for i, m in enumerate((mask8, ~mask8)):
                    valid = mask & wins[:, None] & m
                    parts[j, i, 0] += raw[valid].double().sum()
                    parts[j, i, 1] += 2 * valid.sum()
                    if j == 0:
                        px[i, 0] += (((clean - plan) * actor.ad)[valid].double().square()).sum()
                        px[i, 1] += 2 * valid.sum()
        out = dict(
            clean_and_single=(parts[..., 0] / parts[..., 1]).tolist(),
            px=(px[:, 0] / px[:, 1]).sqrt().tolist(),
        )

    count = (lens + 7) // 8
    per = wins.float() / wins.sum() / count
    gs = []
    for i, m in enumerate((mask8, ~mask8)):
        clear()
        total = 0
        for k, (s, v, w, p) in enumerate(data):
            a, mask = replay.windows(acts, lens, s)
            raw = net.flow.forward(
                *net.inputs(v, w, p), F.pad(a, (0, 30)), noise=ds[k], time=ts[k]
            )[:, :, :2]
            loss = (raw * (mask & m).unsqueeze(-1)).sum((1, 2)) / (2 * mask.sum(1)).clamp_min(1)
            x = 0.25 * (per * loss).sum()
            x.backward()
            total += float(x.detach())
        gs.append(save())

        out["online_" + str(i)] = total
    clear()
    total = 0
    for k, idx in enumerate(replay.demo_ids(1000, 1)[0]):
        v, w, p, a, mask = demo.load(idx)
        x = 0.5 * net(v, w, p, a, mask, ds[46 + k], ts[46 + k]) / (2 * mask.sum()) / 16
        x.backward()
        total += float(x.detach())
    gs.append(save())
    clear()
    norm = torch.stack([x.norm() for x in gs])
    cos = torch.stack([torch.stack([(x @ y) for y in gs]) for x in gs]) / torch.outer(norm, norm)
    out.update(demo=total, gradient_norms=norm.tolist(), cosine=cos.tolist())
    assert torch.isfinite(cos).all()
    return out


@torch.no_grad()
def evaluate(actor, demos, batch, fresh, parent):
    net = actor.net
    noise, times = replay.scheduled_draws(net, 1000, 1, 0, "cuda")
    ids = np.random.default_rng(20270101).choice(25650, 2048, replace=False).reshape(-1, 32)
    # Fixed independent training distribution probe, using the model's noise and time sampling law.
    torch.manual_seed(704287)
    dnoise = net.flow.sample_noise((len(ids) * 32, 50, 32), "cuda").reshape(-1, 32, 50, 32)
    dtime = net.flow.sample_time(len(ids) * 32, "cuda").reshape(-1, 32)
    inputs, actions, lens = replay.current_features(batch)
    mu = batch["mu"].transpose(0, 1).reshape_as(actions)
    wins = batch["reward"].sum(0).bool()
    assert wins.sum() == 10

    def parts(raw, mask):
        st = torch.arange(50, device=mask.device)
        return torch.stack(
            [
                torch.stack([raw[(mask & m)].double().sum(), (mask & m).sum().double() * 2])
                for m in (st < 50, st < 8, st >= 8)
            ]
        )

    def score(v, w, p, action, noise, time):
        return net.flow.forward(
            *net.inputs(v, w, p), F.pad(action, (0, 30)), noise=noise, time=time
        )[:, :, :2]

    res = {}
    for arm in ["SFT", "B", "C", "D"]:
        if arm != "SFT":
            load_fit(actor, arm, fresh, parent)
        stats = torch.zeros((3, 3, 2), device="cuda", dtype=torch.float64)
        for k, index in enumerate(ids):
            v, w, p, a, mask = demos.load(index)
            stats[0] += parts(score(v, w, p, a, dnoise[k], dtime[k]), mask)
        for k, (s, v, w, p) in enumerate(inputs):
            for source, data in enumerate((actions, mu), 1):
                a, mask = replay.windows(data, lens, s)
                torch.testing.assert_close(
                    a[mask & (torch.arange(50, device="cuda") < 8)],
                    batch["act" if source == 1 else "mu"][k][
                        (mask & (torch.arange(50, device="cuda") < 8))[:, :8]
                    ],
                )
                stats[source] += parts(score(v, w, p, a, noise[k], times[k]), mask & wins[:, None])
        metric = (stats[:, :, 0] / stats[:, :, 1]).cpu().numpy()
        assert torch.isfinite(stats).all() and torch.all(stats[..., 1] > 0)
        res[arm] = metric.tolist()
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fresh", type=Path)
    args = parser.parse_args()
    actor, demos, batch, parent = build(args.fresh)
    split = split_online(actor, demos, batch)
    curves = evaluate(actor, demos, batch, args.fresh, parent)
    print(json.dumps(dict(first_update=split, fixed_inputs=curves), indent=2, allow_nan=False))
