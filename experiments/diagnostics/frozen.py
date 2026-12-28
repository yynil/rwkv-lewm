"""Paired PushT probes. No model fitting, calibration, or access to training outputs for writing."""

import hashlib
import numpy as np
import torch
from engine import pixels
from hybrid_models import Model
from windows import digest

P = F = 10
S = 5
SEED = 73021
BATCH = 192
SPLITS = ("train", "val")


def select(d, small=False):
    # Training grid: frame 0,5,... of each episode. t has a legal target at t+50.
    assert np.isfinite(d.raw).all()
    frames, anchors, stats = {}, {}, {}
    for k in SPLITS:
        ii = np.flatnonzero((d.steps % S == 0) & np.isin(d.ids, d.episodes[k]))
        a = ii[(d.steps[ii] >= P * S) & (d.remain[ii] > F * S)]
        assert np.all(d.ids[a - P * S] == d.ids[a + F * S])
        if small:
            # Two time points from four distinct families.
            _, ix = np.unique(d.family[d.ids[a[d.steps[a] == P * S]]], return_index=True)
            first = a[d.steps[a] == P * S][ix]
            first = first[d.remain[first] > (F + 1) * S][:4]
            assert len(first) == 4
            a = np.sort(np.r_[first, first + S])
            ii = np.unique(a[:, None] + S * np.arange(-P, F + 1))
            ii = ii[(ii >= 0) & np.isin(d.ids[ii], d.ids[a])]
        frames[k], anchors[k] = ii, a
        stats[k] = dict(
            n=len(a),
            episode_count=int(np.unique(d.ids[a]).size),
            families=np.unique(d.family[d.ids[a]]).tolist(),
            frames=len(ii),
            anchor_hash=digest(a),
            frame_hash=digest(ii),
        )
    assert not np.intersect1d(stats["train"]["families"], stats["val"]["families"]).size
    a = anchors["val"]
    f = d.family[d.ids[a]]
    # A fixed bijection across families, independent of arm, minibatch, and labels.
    order = np.lexsort((np.random.default_rng(SEED).random(len(a)), f))
    donor = np.empty_like(a)
    donor[order] = a[np.roll(order, len(a) // 2)]
    assert np.all(f != d.family[d.ids[donor]]) and np.array_equal(np.sort(donor), a)
    stats["donor_hash"] = digest(donor)
    return frames, anchors, donor, stats


def load_model(path, arm, device):
    m = Model(arm, device)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    m.requires_grad_(False).eval()
    assert m.token_fusion == "latent_identity" and m.sequence_pos_embedding is None
    assert not m.residual_prediction and m.transition_head is None
    return m


def fingerprint(m):
    assert not any(x.training for x in m.modules()) and not any(
        x.requires_grad for x in m.parameters()
    )
    h = hashlib.sha256()
    for key, v in m.state_dict().items():
        h.update(key.encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def image(m, raw, dev):
    x = pixels(torch.as_tensor(raw), dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        h = m._encoder_forward(x).float()
    return h, m.projector(h)


def encode(m, frames, ii, dev, progress):
    result = np.empty((2, len(ii), 192), np.float32)
    b = 128 if dev == "cuda" else 8
    for j in range(0, len(ii), b):
        raw = np.stack([frames.get(int(i)) for i in ii[j : j + b]])
        h, z = image(m, raw, dev)
        result[:, j : j + len(raw)] = torch.stack([h, z]).cpu().numpy()
        if j % (b * 128) == 0:
            progress(done=j + len(raw), total=len(ii))
    assert np.isfinite(result).all()
    return result


def lookup(ii, z, ids):
    ix = np.searchsorted(ii, ids)
    assert np.array_equal(ii[ix], ids)
    return z[ix]


def physical(d, ids):
    q = d.phys[ids]
    assert q.shape[-1] == 7
    return np.concatenate(
        [q[..., :4], np.sin(q[..., 4:5]), np.cos(q[..., 4:5]), q[..., 5:]], axis=-1
    )


def history_labels(d, a):
    ids = a[:, None] - S * np.arange(1, P + 1)
    blocks = d.raw[ids[..., None] + np.arange(S)].reshape(len(a), P, 10)
    return np.concatenate([physical(d, ids), blocks], axis=-1)


def ridge(x, y):
    # FP64 train-only standardization and normal equations. Same lambda for every representation.
    x = x.astype(np.float64)
    mu = x.mean(0)
    scale = x.std(0).clip(1e-6)
    x = (x - mu) / scale
    dest = y.shape[1:]
    y = y.reshape(len(y), -1).astype(np.float64)
    bias = y.mean(0)
    w = np.linalg.solve(x.T @ x + 0.001 * len(x) * np.eye(x.shape[1]), x.T @ (y - bias))

    def read(v):
        out = ((v.reshape(-1, len(mu)) - mu) / scale) @ w + bias
        return out.reshape(*v.shape[:-1], *dest).astype(np.float32)

    return read


def interventions(arm):
    extra = {"Full": ("kv1", "kv2", "kv5"), "Hybrid": ("drop_R", "drop_KV"), "RWKV": ()}[arm]
    return ("carry", "reset", "recent2", *extra)


def restrict(state, mode, layout):
    if mode.startswith("kv"):
        assert set(layout) == {"F"}
        return tuple(
            tuple(t[:, :, -int(mode[2:]) :].contiguous() for t in layer) for layer in state
        )
    if mode.startswith("drop_"):
        return tuple(
            None if (kind == "R") == (mode == "drop_R") else layer
            for kind, layer in zip(layout, state, strict=True)
        )
    return state


def prefill(m, d, ii, z, a, n, dev):
    ids = a[:, None] + S * np.arange(-n, 0)
    assert np.all(d.ids[ids[:, 0]] == d.ids[a])
    x = torch.as_tensor(lookup(ii, z, ids), device=dev)
    u = torch.as_tensor(
        d.action[a[:, None] + np.arange(-n * S, 0)].reshape(len(a), n, 10), device=dev
    )
    return m.predict(x, m.action_encoder(u))[1]


def readout(m, x, zero, state):
    # Constant physical zero control; never expose a future action to a history probe.
    y, _ = m.dynamics(x[:, None], state, cond=m.action_encoder(zero))
    return torch.cat([x, y[:, 0]], dim=-1).cpu().numpy()


def rollout(m, x, state, controls, mode):
    out = []
    for j in range(F):
        if mode.startswith("kv"):
            state = restrict(state, mode, m.dynamics.layout)
        y, state = m.predict(x[:, None], m.action_encoder(controls[:, j : j + 1]), state)
        x = y[:, 0]
        out.append(x)
    return torch.stack(out, 1).cpu().numpy()


def controls(d, a, dev):
    return torch.as_tensor(
        d.action[a[:, None] + np.arange(F * S)].reshape(len(a), F, 10), device=dev
    )


def collect(m, d, arm, ii, z, a, donor, dev, progress):
    val = donor is not None
    modes = interventions(arm)
    history = {k: np.empty((len(a), 384), np.float32) for k in (*modes, "episode")}
    pred = {}
    if val:
        history["swap"] = np.empty_like(history["carry"])
        pred = {
            k: np.empty((len(a), F, 192), np.float32)
            for k in (*history, "wrong_action", "masked", "masked_reset")
        }
        grey = np.full((1, 224, 224, 3), 127, np.uint8)
        hidden = image(m, grey, dev)[1]
    zero = torch.tensor(
        -np.array(d.info["action_mean"]) / d.info["action_std"], device=dev, dtype=torch.float32
    ).repeat(S)

    def batches():
        for j in range(0, len(a), BATCH):
            yield np.arange(j, min(j + BATCH, len(a))), P, False
        # Unpadded true episode prefix, grouped by its exact length.
        past = d.steps[a] // S
        for n in np.unique(past):
            group = np.flatnonzero(past == n)
            for j in range(0, len(group), BATCH):
                yield group[j : j + BATCH], int(n), True

    done = 0
    for ix, n, whole in batches():
        t = a[ix]
        x = torch.as_tensor(lookup(ii, z, t), device=dev)
        state = prefill(m, d, ii, z, t, n, dev)
        states = (
            {"episode": state}
            if whole
            else dict(carry=state, reset=None, recent2=prefill(m, d, ii, z, t, 2, dev))
        )
        if not whole:
            for mode in modes[3:]:
                states[mode] = restrict(state, mode, m.dynamics.layout)
            if val:
                states["swap"] = prefill(m, d, ii, z, donor[ix], P, dev)
        for mode, s in states.items():
            history[mode][ix] = readout(m, x, zero.expand(len(t), 1, -1), s)
        if val:
            u = controls(d, t, dev)
            if not whole:
                states.update(wrong_action=state, masked=state, masked_reset=None)
            for mode, s in states.items():
                obs = hidden.expand_as(x) if mode.startswith("masked") else x
                ctrl = controls(d, donor[ix], dev) if mode == "wrong_action" else u
                pred[mode][ix] = rollout(m, obs, s, ctrl, mode)
        done += len(t)
        if done // (16 * BATCH) != (done - len(t)) // (16 * BATCH) or done == 2 * len(a):
            progress(done=done, total=2 * len(a))
    assert done == 2 * len(a) and all(
        np.isfinite(v).all() for v in [*history.values(), *pred.values()]
    )
    return history, pred


def errors(y, q):
    def angle(x):
        return np.arctan2(x[..., 4], x[..., 5])

    a = angle(y) - angle(q)
    return dict(
        agent_px=np.linalg.norm(y[..., :2] - q[..., :2], axis=-1),
        block_px=np.linalg.norm(y[..., 2:4] - q[..., 2:4], axis=-1),
        angle_deg=np.rad2deg(np.abs(np.arctan2(np.sin(a), np.cos(a)))),
        agent_velocity=np.linalg.norm(y[..., 6:8] - q[..., 6:8], axis=-1),
    )


def score(d, ids, a, encoded, hist, preds):
    # Each stored array is [family, lag]. Weight families equally, then windows within family.
    i = a["val"]
    family = d.family[d.ids[i]]
    groups = [np.flatnonzero(family == g) for g in np.unique(family)]

    def grouped(x):
        return np.stack([x[ix].mean(axis=0, dtype=np.float64) for ix in groups])

    def reduce(metrics):
        return {k: grouped(x) for k, x in metrics.items()}

    tr = history_labels(d, a["train"])
    gt = history_labels(d, i)
    sections = {"history": {}, "future": {}}
    targets = dict(
        agent=slice(0, 2),
        block=slice(2, 4),
        angle=slice(4, 6),
        velocity=slice(6, 8),
        action=slice(8, 18),
    )
    center = grouped(gt).mean(0)
    den = {k: grouped(((gt - center)[..., sl] ** 2).sum(-1)).mean(0) for k, sl in targets.items()}
    assert all(np.all(v > 0) for v in den.values())
    for mode, x in hist["train"].items():
        probe = ridge(x, tr)
        for key in [mode, "swap"] if mode == "carry" else [mode]:
            y = probe(hist["val"][key])
            r = reduce(errors(y, gt))
            for name, sl in targets.items():
                mse = grouped(((y - gt)[..., sl] ** 2).sum(-1))
                r[name + "_r2"] = 1 - mse / den[name]
            r["action_rmse"] = np.sqrt(grouped(((y - gt)[..., 8:] ** 2).mean(-1)))
            sections["history"][key] = r
    base = sections["history"]["reset"]
    for r in sections["history"].values():
        for name in targets:
            k = name + "_r2"
            r[name + "_gain"] = r[k] - base[k]
    decoder = ridge(encoded["train"][1], physical(d, ids["train"]))
    frames = i[:, None] + S * np.arange(1, F + 1)
    z = encoded["val"][1]
    true = lookup(ids["val"], z, frames)
    cur = lookup(ids["val"], z, i[:, None])
    now = physical(d, i[:, None])
    goal = physical(d, frames)
    for mode, q in [
        *preds.items(),
        ("persist_z", np.broadcast_to(cur, true.shape)),
        ("observed_z", true),
    ]:
        r = errors(decoder(q), goal)
        r["latent_mse"] = np.square(q - true).mean(-1)
        sections["future"][mode] = reduce(r)
    sections["future"]["persist_physics"] = reduce(errors(now, goal))
    return dict(
        families=np.unique(family).tolist(),
        counts=[len(ix) for ix in groups],
        **{
            section: {
                k: {name: v.tolist() for name, v in metrics.items()} for k, metrics in modes.items()
            }
            for section, modes in sections.items()
        },
    )


def transfer(m, dev, small, progress):
    """Exploratory PushT -> TwoRoom. No model/BN adaptation. Source action semantics may differ."""
    from constants import H5
    from windows import Frames, make_episode_split
    import h5py
    import json

    with h5py.File(H5, "r") as f:
        starts, lengths = f["ep_offset"][:], f["ep_len"][:]
        pos = f["pos_agent"][:]
        act = f["action"][:]
    ep = make_episode_split(len(starts), 0.2, 42)
    assert len(ep[0]) == 8000 and len(ep[1]) == 2000 and not np.intersect1d(*ep).size
    good = np.isfinite(act).all(-1)
    train = np.isin(np.repeat(np.arange(len(starts)), lengths), ep[0])
    std, mean = torch.std_mean(torch.as_tensor(act[train & good]), dim=0)
    actions = (act - mean.numpy()) / std.numpy()
    assert pos.shape == (lengths.sum(), 2)
    result = dict(
        source=json.loads((H5.parent / "source.json").read_text())["sha"],
        mean=mean.tolist(),
        std=std.tolist(),
    )
    readers = {}
    for k, g in zip(SPLITS, ep, strict=True):
        # Exactly one fixed 2+10 window per eligible episode; final frame needs no action.
        g = np.sort(g[lengths[g] > 60])
        start = starts[g]
        assert good[start[:, None] + np.arange(60)].all()
        if small:
            start = start[:4]
        ids = start[:, None] + np.arange(0, 61, 5)
        result[k] = dict(n=len(start), hash=digest(ids))
        h, z = encode(m, Frames(), ids.ravel(), dev, progress)
        if k == "train":
            for name, x in (("H", h), ("Z", z)):
                readers[name] = ridge(x, pos[ids.ravel()])
        else:
            frames = ids[:, 3:]
            gt = pos[frames]
            for name, x in (("H", h), ("Z", z)):
                y = readers[name](x.reshape(len(ids), 13, 192)[:, 3:])
                result[name] = dict(
                    distance=float(np.linalg.norm(y - gt, axis=-1).mean()),
                    r2=float(1 - ((y - gt) ** 2).sum() / ((gt - gt.mean((0, 1))) ** 2).sum()),
                )
            z = z.reshape(len(ids), 13, 192)
            preds = {name: [] for name in ("carry", "reset", "wrong_action")}
            u = actions[start[:, None] + np.arange(60)].reshape(len(start), 12, 10)
            wrong = np.roll(u, len(u) // 2, axis=0)
            for j in range(0, len(z), BATCH):
                ix = slice(j, j + BATCH)
                x = torch.as_tensor(z[ix, :3], device=dev)
                act = torch.as_tensor(u[ix], device=dev)
                state = m.predict(x[:, :2], m.action_encoder(act[:, :2]))[1]
                for name in preds:
                    ctrl = (
                        torch.as_tensor(wrong[ix, 2:], device=dev)
                        if name == "wrong_action"
                        else act[:, 2:]
                    )
                    q = rollout(m, x[:, 2], None if name == "reset" else state, ctrl, name)
                    preds[name].append(readers["Z"](q))
            dist = {k: np.concatenate(v) for k, v in preds.items()}
            dist.update(
                persist_physics=pos[ids[:, 2:3]],
                persist_z=readers["Z"](z[:, 2:3]),
                observed_z=readers["Z"](z[:, 3:]),
            )
            result["by_episode"] = {
                k: np.linalg.norm(y - gt, axis=-1).tolist() for k, y in dist.items()
            }
    return result


def check_causality(m, d, arm, ii, a, donor, dev):
    """Preflight on the real model, isolated synthetic embeddings and a real action prefix."""
    i = a[:1]
    ids = i[:, None] - np.arange(1, P + 1) * S
    labels = history_labels(d, i)
    np.testing.assert_array_equal(labels[..., :4], d.phys[ids, :4])
    np.testing.assert_array_equal(labels[..., 8:10], d.raw[ids])
    np.testing.assert_array_equal(labels[:, 0, -2:], d.raw[i - 1])
    z = np.random.default_rng(SEED).standard_normal((len(ii), 192), dtype=np.float32)
    state = prefill(m, d, ii, z, i, P, dev)
    x = torch.as_tensor(lookup(ii, z, i), device=dev)
    control = controls(d, i, dev)
    q = rollout(m, x, state, control, "carry")
    z[ii > i[0]] = 123
    state2 = prefill(m, d, ii, z, i, P, dev)
    changed = control.clone()
    changed[:, 3:] += 1
    other = rollout(m, x, state2, changed, "carry")
    np.testing.assert_array_equal(q[:, :3], other[:, :3])
    assert not np.array_equal(q[:, 3:], other[:, 3:])
    assert d.family[d.ids[donor[0]]] != d.family[d.ids[i[0]]]
    if arm == "Full":
        assert all(s[0].shape[2] == 2 for s in restrict(state, "kv2", m.dynamics.layout))
    if arm == "Hybrid":
        assert sum(x is None for x in restrict(state, "drop_R", m.dynamics.layout)) == 6
        assert sum(x is None for x in restrict(state, "drop_KV", m.dynamics.layout)) == 2
