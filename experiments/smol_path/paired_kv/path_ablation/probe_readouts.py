"""Grouped linear probes for the cached causal readouts from the PushT SFT study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import layer_norm

N = 206
ALPHAS = (0.001, 0.01, 0.1)
FEATURE_HASH = "8796442fb3a8de4a5c6d9f403e838417523c5feea017ee5901a21d8a4cd33b4b"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_dict(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def load(path, taps, data):
    spec = json.loads((path / "study2/Hybrid-1000/spec.json").read_bytes())
    weights = path / "adapt/cal-10.pt"
    cache = path / "expert-inputs.pt"
    assert digest(taps) == spec["tokens"] and digest(weights) == spec["cal"]
    assert digest(data) == spec["data"] and digest(cache) == FEATURE_HASH
    w = tensor_dict(weights)
    x = tensor_dict(taps)["taps"]
    saved = tensor_dict(cache)
    assert all(spec[k] == v for k, v in saved["spec"].items())
    assert x.shape == (25650, 16, 192) and torch.isfinite(x).all()
    z = saved["features"][:, 1]
    assert z.shape == (25650, 192) and torch.isfinite(z).all()
    # The last saved residual is just before EpisodeDynamics.norm.
    y = layer_norm(x[:, -1], (192,), w["dynamics.norm.weight"], w["dynamics.norm.bias"])
    mid = layer_norm(x[:, 7], (192,))
    candidates = {
        "Position only": [],
        "Current Z": [z],
        "Block 4 before norm": [x[:, 7]],
        "Block 8 before norm": [x[:, -1]],
        **{f"Block {i} normalized": [layer_norm(x[:, 2*i-1], (192,))] for i in range(1, 8)},
        "Final": [y],
        "Final + block 4": [y, mid],
        "Final + Z": [y, z],
        "Final + block 8 before norm": [y, x[:, -1]],
        "PCA final + block 4": [y, mid],
        "PCA final + Z": [y, z],
        "PCA final + block 8 before norm": [y, x[:, -1]],
        "Duplicate final": [y, y],
    }
    with np.load(data, allow_pickle=False) as d:
        ep, t, p, a = (d[k] for k in ("ep", "frame", "pos", "act"))
    np.testing.assert_array_equal(np.unique(ep), np.arange(N))
    np.testing.assert_array_equal(np.flatnonzero(t == 0), np.r_[0, np.flatnonzero(np.diff(ep)) + 1])
    idx = np.flatnonzero(ep[:-7] == ep[7:])
    assert len(idx) == 25650 - 7*N
    win = idx[:, None] + np.arange(8)
    assert (t[win] == t[idx, None] + np.arange(8)).all()
    position = p[idx].astype(float)
    target = (a[win] - position[:, None]).reshape(len(idx), 16)
    groups = ep[idx]
    fold = np.empty(N, dtype=np.int32)
    fold[np.random.default_rng(63019).permutation(N)] = np.arange(N) % 5
    return candidates, idx, position, target, groups, fold[groups]


def predict(x, target, fold, streams, pca):
    errors = np.full((len(ALPHAS), len(x), 8), np.nan)
    for j in range(5):
        train = fold != j
        xx = (x - x[train].mean(0)) / x[train].std(0).clip(min=1e-8)
        if streams > 1:
            xx[:, 2:] /= np.sqrt(streams)
        if pca:
            a = xx[train, 2:]
            _, directions = np.linalg.eigh(a.T @ a)
            xx = np.hstack((xx[:, :2], xx[:, 2:] @ directions[:, -192:]))
            xx[:, 2:] /= np.sqrt(np.mean(xx[train, 2:]**2))
        b = target[train].mean(0)
        a = xx[train]
        gram = a.T @ a
        rhs = a.T @ (target[train] - b)
        for i, reg in enumerate(ALPHAS):
            weights = np.linalg.solve(gram + len(a)*reg*np.eye(len(gram)), rhs)
            delta = xx[~train] @ weights + b - target[~train]
            errors[i, ~train] = np.linalg.norm(delta.reshape(-1, 8, 2), axis=-1)
    assert np.isfinite(errors).all()
    return errors.mean(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fresh", "taps", "data"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    choices, idx, p, target, group, fold = load(args.fresh, args.taps, args.data)
    scores = {}
    for name, streams in choices.items():
        x = np.hstack([p] + [v.numpy()[idx] for v in streams]).astype(float, copy=False)
        scores[name] = predict(x, target, fold, len(streams), name.startswith("PCA"))
    np.testing.assert_allclose(scores["Duplicate final"], scores["Final"], rtol=1e-8, atol=1e-8)
    draws = np.random.default_rng(6750).integers(0, N, (10000, N))
    n = np.bincount(group)[draws].sum(1)
    print("| Inputs | Width | 0.001 | 0.01 | 0.1 | Difference from final at 0.01 [95%] |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, errors in scores.items():
        delta = errors[1] - scores["Final"][1]
        dist = np.bincount(group, weights=delta)[draws].sum(1) / n
        lo, hi = np.quantile(dist, [0.025, 0.975])
        width = 192 if name.startswith("PCA") else 192 * len(choices[name])
        a, b, c = errors.mean(1)
        print(f"| {name} | {width} | {a:.3f} | {b:.3f} | {c:.3f} | "
              f"{delta.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to check source identity and window boundaries")
    main()
