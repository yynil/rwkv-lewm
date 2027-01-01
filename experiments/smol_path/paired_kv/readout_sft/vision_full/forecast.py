"""Offline open-loop probes on a common, previously recorded A panel.

Each scene starts at reset. A prefix of logged relative actions is known
exogenously. No future frame is fed into a prediction, and no checkpoint
is selected or trained on these archives.
"""

import torch
import numpy as np

HORIZONS = (1, 4, 8, 16)


def collect(r):
    if not np.array_equal(r["seeds"], np.arange(r["seeds"][0], r["seeds"][0] + 10)):
        raise ValueError("Nonconsecutive panel")
    n = r["lengths"].astype(int)
    start = np.r_[0, np.cumsum(n)[:-1]]
    pix = start + np.arange(len(n))
    assert len(r["rgb"]) == len(r["agent"]) == sum(n) + 10
    frames = r["rgb"][pix[:, None] + np.minimum(n[:, None], 5 * np.arange(17))]
    ix = np.minimum(np.arange(80), n[:, None] - 1)
    commands = r["action"][start[:, None] + ix] - r["agent"][pix[:, None] + ix]
    return frames, commands.astype(np.float32).reshape(10, 16, 5, 2), n


def spread(x):
    x = x.detach().cpu().double()
    x = x - x.mean(0)
    vals = torch.linalg.svdvals(x).square()
    probs = vals / vals.sum().clamp_min(1e-30)
    return dict(
        energy=float(x.square().sum(1).mean()),
        rank=float((-(probs * probs.clamp_min(1e-30).log()).sum()).exp()),
    )


@torch.no_grad()
def predict(actor, sets):
    import prefix_jepa

    frames, commands, lengths = (np.concatenate(group) for group in zip(*sets, strict=True))
    world, m = actor.world, actor.world.m
    m.eval()
    actor.front.eval()
    rgb = torch.from_numpy(frames).flatten(0, 1)
    h, z = (
        torch.cat(parts).reshape(len(lengths), 17, 192)
        for parts in zip(*(world.encode(actor.front(x)) for x in rgb.split(32)), strict=True)
    )
    action = torch.as_tensor(commands, device=z.device)
    answer = {"H": spread(h[:, 0]), "Z": spread(z[:, 0]), "predictions": {}}
    for horizon in HORIZONS:
        ix = np.flatnonzero(lengths >= horizon * 5)
        assert len(ix) >= 2
        origin, target, u = z[ix, 0], z[ix, horizon], action[ix, :horizon]

        def mse(v):
            return float((target - v).square().mean())

        result = {"count": len(ix), "persistence": mse(origin)}
        for suffix, actions in (("", u), ("_shuffled", u.roll(1, 0))):
            prev, state = origin, None
            for j in range(horizon):
                y, state = world.step(prev, state, actions[:, j])
                prev = m.pred_proj(y)
            result["recursive" + suffix] = mse(prev)
            c = (actions.flatten(2) / 100 - world.mu) / world.std
            direct = prefix_jepa.query(m, origin, torch.zeros_like(origin), c)
            result["direct" + suffix] = mse(direct[:, -1])
        assert all(np.isfinite(value) and value >= 0 for value in result.values())
        answer["predictions"][str(horizon)] = result
    return answer


@torch.no_grad()
def probe(q, actor, folder, spec, j, weight, stop, held):
    from protocol import sha, read

    tag, first = ("new", 73000) if held else ("eval", 1000)
    ref = folder.parents[2] / "readouts1/A-1000"
    panel = ref / f"{tag}-40000.json"
    template = read(panel)
    meta = dict(
        source=sha(panel),
        step=j,
        sha=weight,
        panel=tag,
        code=spec["code"],
        arm=spec["arm"],
        seed=spec["seed"],
    )
    dest = folder / f"forecast-{tag}-{j:05d}.json"
    if dest.is_file():
        assert read(dest)["meta"] == meta
        return
    sets = []
    for i, block in enumerate(template["blocks"]):
        stop()
        archive = ref / "blocks" / f"{first}-40000-{i}.npz"
        assert sha(archive) == block["archive_sha"]
        with np.load(archive, allow_pickle=False) as r:
            assert int(r["seeds"][0]) == first + 10 * i
            sets.append(collect(r))
    assert len(sets) == 10
    result = predict(actor, sets)
    q.tower.atomic(dest, dict(meta=meta, **result))
