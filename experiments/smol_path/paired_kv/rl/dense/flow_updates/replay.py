"""Positive-only trajectory training. The only outcome used for weighting is actual success."""

import hashlib

TAPS = "97495076ad87ef935bf09f95bf4785ed0faafa004d38f54055fe8c23fdcafce2"
DEMO_BATCHES = 16
REPLAY_INTERVAL = 40


def weights(cell, wins):
    import numpy as np

    hits = np.asarray(wins, dtype=np.float64)
    assert hits.shape == (32,) and np.isin(hits, [0, 1]).all()
    if cell == "B":
        w = hits
    elif cell == "C":
        grouped = hits.reshape(8, 4)
        w = np.maximum(grouped - grouped.mean(1, keepdims=True), 0).ravel()
    else:
        raise ValueError("Replay is exclusive to B/C")
    return w / max(w.sum(), 1e-12)


def demo_ids(seed, j):
    import numpy as np

    assert seed in (1000, 2000) and 1 <= j <= 96
    return (
        np.random.default_rng(18_000_000 + 1000 * seed + j)
        .choice(25650, size=(2, DEMO_BATCHES, 32), replace=False)
        .astype(np.int64)
    )


def evidence(cell, seed, j, current, historical, source_sha):
    a, b = (weights(cell, x) for x in (current, historical))
    ids = demo_ids(seed, j)
    spec = dict(win_weight=a, archive_weight=b, demo_ids=ids, archive_sha=source_sha)
    stats = dict(
        positive=int((a > 0).sum()),
        historical=int((b > 0).sum()),
        archive_sha=source_sha,
        demo_sha=hashlib.sha256(ids.tobytes()).hexdigest(),
        demo_mass=1.0 - 0.25 * int(a.any()) - 0.25 * int(b.any()),
    )
    return spec, stats


def windows(actions, lengths, start):
    """Every target is an executed command. Clamp the input and mask its repeated suffix."""
    import torch

    assert actions.ndim == 3 and actions.shape[-1] == 2 and lengths.shape == (len(actions),)
    ix = torch.arange(50, device=actions.device)[None] + start
    last = lengths[:, None] - 1
    return actions.gather(1, ix.minimum(last)[..., None].expand(-1, -1, 2)), ix <= last


def check_archive(data, seed, j, expected):
    import numpy as np

    base = 8000000 + seed * 1000 + (j - 1) * 8
    np.testing.assert_array_equal(data["seeds"], base + np.arange(32) // 4)
    assert int(data["round"]) == j and int(data["seed"]) == seed
    assert str(data["method"]) == expected and not bool(data["recovered"])
    assert np.array_equal(data["hit"], data["binary"].sum(0))
    assert np.array_equal(data["lengths"], data["count"].sum(0))
    assert np.array_equal(data["state"][np.cumsum(data["lengths"] + 1) - 1, 8] > 0.95, data["hit"])
    assert not np.isin(data["seeds"], np.r_[1000:1100, 73000:73100]).any()


def load_demos(q, directory):
    import torch
    from observations import Batches

    hist = q.read(directory / "history.json")
    assert hist["frames"] == 25650 and hist["replay_max_relative"] < 0.025
    path = directory / "taps.pt"
    assert q.tower.sha(path) == hist["digest"] == TAPS
    info = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert info["spec"] == q.read(directory / "spec.json") and torch.isfinite(info["taps"]).all()
    grid = q.getdemo()
    assert grid.dtype == torch.bfloat16 and grid.shape == (25650, 64, 960)
    return Batches(grid, info["taps"], torch.cuda.current_device())


def historical_features(actor, old, batch, stop, first):
    """Replay the phase-zero recurrent state, aligned with every fifth policy call."""
    import torch
    import numpy as np

    device = actor.pm.device
    lengths = old["lengths"]
    ids = np.arange(32)
    rgb, agent, cmd = old["rgb"], old["agent"], old["action"]
    f0 = np.cumsum(lengths + 1) - lengths - 1
    a0 = f0 - ids
    assert len(rgb) == sum(lengths) + 32 and len(cmd) == sum(lengths)
    actual = old["sampled"].swapaxes(0, 1).reshape(32, -1, 2).copy()
    active = np.arange(actual.shape[1])[None] < lengths[:, None]
    np.testing.assert_allclose(
        actual[active] * old["action_scale"] + old["action_offset"], cmd, atol=6e-5, rtol=1e-6
    )
    inputs = []
    state = None
    worst = 0.0
    with torch.no_grad():
        for t in range(0, int(lengths.max()), 5):
            stop()
            live = t < lengths
            index = f0 + np.minimum(t, lengths)
            v = actor.front(torch.from_numpy(rgb[index]))
            z = actor.world.encode(v)[1]
            if t % REPLAY_INTERVAL == 0:
                w = actor.query(z, state)
                p = (
                    torch.as_tensor(agent[index], device=device, dtype=torch.float32) - actor.pm
                ) / actor.ps
                # At reset both runs see exactly the same scene. At round one the policies match too.
                if first or t == 0:
                    for got, k in ((v, "v"), (w, "w"), (p, "p")):
                        ref = batch[k][t // 8, live].float()
                        err = float((got[live].float() - ref).norm() / ref.norm().clamp_min(1e-8))
                        assert err < 0.001, (t, k, err)
                        worst = max(worst, err)
                inputs.append((t, v, w, p))
            if t + 5 >= lengths.max():
                break
            idx = np.minimum(t + np.arange(5), lengths[:, None] - 1)
            u = cmd[a0[:, None] + idx] - agent[f0[:, None] + idx]
            u = np.where((t + 5 < lengths)[:, None, None], u, 0.0)
            _, state = actor.world.step(
                z, state, torch.as_tensor(u, dtype=torch.float32, device=device)
            )
    return (
        inputs,
        torch.as_tensor(actual, device=device),
        torch.as_tensor(lengths, device=device),
    ), worst


def current_features(batch):
    inputs = [
        (8 * t, *items)
        for t, items in enumerate(zip(batch["v"], batch["w"], batch["p"], strict=True))
    ]
    return inputs, batch["act"].transpose(0, 1).reshape(32, -1, 2), batch["count"].sum(0)


def scheduled_draws(net, seed, j, epoch, device):
    """Isolated CFM stream, with fixed offsets even when a source has no positives."""
    import torch

    key = 290_000_000 + seed * 10_000 + 2 * j + epoch
    with torch.random.fork_rng(devices=[device]):
        torch.random.default_generator.manual_seed(key)
        torch.cuda.manual_seed(key)
        n = (38 + 8 + DEMO_BATCHES) * 32
        noise = net.flow.sample_noise((n, 50, 32), device)
        t = net.flow.sample_time(n, device)
    return noise.view(-1, 32, 50, 32), t.view(-1, 32)


def update(learner, batch, archive, fields, info, j, stop, demos):
    import torch
    from torch.nn import functional as F

    assert learner.value is None and len(learner.opt.param_groups) == 1
    net = learner.net.eval()
    device = batch["act"].device
    n = int((batch["count"] > 0).sum())
    current = current_features(batch)
    records = []
    draws = hashlib.sha256()
    for epoch in range(2):
        stop()
        learner.opt.zero_grad(set_to_none=True)
        net.zero_grad(set_to_none=True)
        noise, times = scheduled_draws(net, learner.seed, j, epoch, device)
        for tensor in (noise, times):
            draws.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        parts = torch.zeros(3, device=device)
        for s, (data, stride, key, base) in enumerate(
            ((current, 8, "win_weight", 0), (archive, 40, "archive_weight", 38))
        ):
            if not fields[key].any():
                continue
            inputs, actions, lengths = data
            count = (lengths + stride - 1) // stride
            per = torch.as_tensor(fields[key], dtype=torch.float32, device=device) / count
            for i, (t, v, w, p) in enumerate(inputs):
                if i % 8 == 0:
                    stop()
                assert t == i * stride
                target, mask = windows(actions, lengths, t)
                idx = base + i
                raw = net.flow.forward(
                    *net.inputs(v, w, p), F.pad(target, (0, 30)), noise=noise[idx], time=times[idx]
                )
                loss = (raw[:, :, :2].float() * mask.unsqueeze(-1)).sum((1, 2)) / (
                    2 * mask.sum(1)
                ).clamp_min(1)
                value = (loss * per).sum()
                parts[s] += value.detach()
                (value * 0.25).backward()
        for i, ids in enumerate(fields["demo_ids"][epoch]):
            if i % 8 == 0:
                stop()
            v, w, p, target, mask = demos.load(ids)
            value = net(v, w, p, target, mask, noise[46 + i], times[46 + i]) / (
                2 * mask.sum()
            ).clamp_min(1)
            value = value / DEMO_BATCHES
            parts[2] += value.detach()
            (value * info["demo_mass"]).backward()
        assert torch.isfinite(parts).all()
        grad = float(learner.optimize())
        online, history, demo = parts.tolist()
        records.append(
            dict(
                grad=grad,
                cfm_current=online,
                cfm_replay=history,
                cfm_demo=demo,
                loss=0.25 * (online + history) + info["demo_mass"] * demo,
            )
        )
    return dict(active=n, epochs=records, cfm_draw_sha=draws.hexdigest())
