"""Build causal, body-relative PushT examples. No images, score, goal or termination channels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np

PAST, FUTURE, LENGTH = 3, 4, np.sqrt(3000.0)
PANELS = ((1000, 100), (73000, 100), (41000000, 1000))


def xy(x):
    return x[..., 0] + 1j * x[..., 1]


def contact(p):
    q1 = np.clip(p.real, -60, 60) + 1j * np.clip(p.imag, -45, -15)
    q2 = np.clip(p.real, -15, 15) + 1j * np.clip(p.imag, -15, 75)
    r = np.where(abs(q1 - p) <= abs(q2 - p), q1, q2)
    g = abs(r - p)
    n = (r - p) / np.maximum(g, 1e-6)
    return r - 15 * n, n, g - 15


def anchor(site, n, gap):
    return np.stack(
        [
            site.real / 80,
            site.imag / 80,
            n.real,
            n.imag,
            (site.conj() * n).imag / 60,
            np.clip(gap / 10, -2, 4),
        ],
        axis=-1,
    )


def examples(obs, cmd, off):
    # Only states at t-3..t are visible to the predictor. Match the Pymunk rotation centre.
    assert obs.shape[1] == 5 and cmd.shape[1] == 2
    u = np.exp(1j * obs[:, 2])
    c = xy(obs[:, :2]) + 45j * u
    p = xy(obs[:, 3:5])
    site, n, g = contact((p - c) / u)
    idx = off[:, None] + np.arange(-PAST, FUTURE + 1)
    proj = (u[off] * n[off]).conj()[:, None]
    base = anchor(site[off], n[off], g[off])
    dp = (p[idx[:, : PAST + 1]] - p[off, None]) * proj
    dc = (c[idx] - c[off, None]) * proj
    da = np.angle(u[idx] * u[off, None].conj()) * LENGTH
    pose = np.stack([dc.real, dc.imag, da], axis=-1)
    x = np.concatenate(
        [
            np.broadcast_to(base[:, None], (len(off), PAST + 1, 6)),
            np.stack([dp.real, dp.imag], axis=-1) / 30,
            pose[:, : PAST + 1] / 30,
        ],
        axis=-1,
    )
    move = (xy(cmd)[idx[:, :-1]] - p[off, None]) * proj
    a = np.stack([move.real, move.imag], axis=-1) / 40
    return [x, a, pose[:, PAST + 1 :]]


def atomic_json(path, obj):
    path = Path(path)
    with path.with_suffix(".tmp").open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(path.with_suffix(".tmp"), path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(root, out, validation_groups=None):
    files = sorted(root.glob("*.npz"))
    assert files
    rng = np.random.default_rng(12407)
    keys = ["train", "val"]
    data = {k: [] for k in keys}
    seeds = {k: set() for k in keys}
    counts = {
        k: dict(episodes=0, success=0, failed=0, steps=0, windows=0, near=0)
        for k in keys
    }
    episode_hashes = {k: set() for k in keys}
    poses = {k: set() for k in keys}
    by_source = {}
    for f in files:
        with np.load(f, allow_pickle=False) as w:
            lengths, reset, hit = w["lengths"], w["seeds"], w["hit"]
            states = np.ascontiguousarray(w["state"][:, :5])
            acts = w["action"]
        assert (
            len(lengths) == len(reset) == len(hit)
            and len(acts) == sum(lengths)
            and len(states) == len(acts) + len(hit)
        )
        assert np.isfinite(states).all() and np.isfinite(acts).all()
        source = f.stem.split("_")[0]
        by_source[source] = by_source.get(source, 0) + len(reset)
        a0 = s0 = 0
        for length, seed, success in zip(lengths, reset, hit, strict=True):
            seed = int(seed)
            # Never stratify, select windows or weight losses by success.
            key = "val" if seed % 10 == 0 else "train"
            seeds[key].add(seed)
            obs = states[s0 : s0 + length + 1]
            cmd = acts[a0 : a0 + length]
            poses[key].add(tuple(obs[0].round(6)))
            episode_hashes[key].add(
                hashlib.sha256(obs.tobytes() + cmd.tobytes()).digest()
            )
            s0 += length + 1
            a0 += length
            st = counts[key]
            st["episodes"] += 1
            st["success"] += int(success)
            st["failed"] += int(not success)
            st["steps"] += int(length)
            if length < PAST + FUTURE:
                continue
            rel = (xy(obs[:, 3:5]) - xy(obs[:, :2])) * np.exp(-1j * obs[:, 2]) - 45j
            _, _, g = contact(rel)
            off = np.arange(PAST, length - FUTURE + 1)
            gap = g[off]
            near = off[(gap >= -4) & (gap <= 4)]
            approach = off[(gap > 4) & (gap <= 32)]
            near = rng.choice(near, min(len(near), 16), replace=False)
            approach = rng.choice(approach, min(len(approach), 4), replace=False)
            rows = np.r_[near, approach]
            if len(rows):
                if validation_groups is not None and key == "val":
                    validation_groups.extend([seed] * len(rows))
                data[key].append(examples(obs, cmd, rows))
                st["windows"] += len(rows)
                st["near"] += len(near)
    for bucket in [seeds, poses, episode_hashes]:
        assert bucket["val"].isdisjoint(bucket["train"])
    for k in keys:
        assert all(seeds[k].isdisjoint(range(s, s + n)) for s, n in PANELS)
        stats = counts[k]
        stats.update(
            distinct_starts=len(seeds[k]),
            distinct_initial_states=len(poses[k]),
            distinct_episodes=len(episode_hashes[k]),
        )
        x, a, y = [np.concatenate(t).astype("f") for t in zip(*data[k])]
        assert len(x) == len(a) == len(y) == stats["windows"] and all(
            np.isfinite(t).all() for t in (x, a, y)
        )
        np.savez(out / (k + ".npz"), x=x, a=a, y=y)
    rec = dict(
        files=len(files),
        sources=by_source,
        split="val if simulator reset seed modulo 10 equals 0",
        **counts,
    )
    atomic_json(out / "data.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    build(args.archive, args.out)
