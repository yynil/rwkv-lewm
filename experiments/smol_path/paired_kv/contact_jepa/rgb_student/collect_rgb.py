"""Check saved runs and export aggregate metrics only. No private rollouts."""

import argparse
import json
from pathlib import Path
import torch
import numpy as np
from bank import sha, atomic_json

PANELS = {
    "dev-v1": ("run", 43500000, 100, 3),
    "dev-v2": ("run2", 43500000, 100, 2),
    "legacy": ("run2", 42000000, 100, 5),
    "formal": ("run2", 44000000, 100, 12),
    "formal1k": ("run2", 44000000, 1000, 2),
    "paired-v2": ("run2", 45000000, 100, 10),
    "paired-v3": ("run3", 45000000, 100, 12),
    "wide1k": ("run3", 45000000, 1000, 3),
    "transfer": ("run3", 46000000, 100, 2),
    "video100": ("video", 46000000, 100, 8),
    "video1k": ("video", 46000000, 1000, 1),
    "paired-v4": ("video", 47000000, 100, 4),
    "paired-control": ("control", 47000000, 100, 4),
    "paired-v5": ("joint", 47000000, 100, 13),
    "joint1k": ("joint", 47000000, 1000, 2),
    "last-panel": ("styled", 48000000, 100, 11),
    "source-size": ("styled", 48000000, 100, 2),
    "style1k": ("styled", 48000000, 1000, 2),
    "style-before": ("joint", 48000000, 100, 8),
    "style-after": ("styled", 48000000, 100, 8),
}


def read(p):
    return json.loads(p.read_text())


def ck(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def collect(base):
    runs = {}
    for name in dict.fromkeys(x[0] for x in PANELS.values()):
        d = base / name
        r = ck(d / "last.pt")
        enc = ck(d / "encoder.pt")
        assert r["history"] == read(d / "epochs.json")
        assert len(r["history"]) == r["config"]["epochs"]
        assert all(
            torch.equal(w, r["model"]["encoder." + key]) and torch.isfinite(w).all()
            for key, w in enc.items()
        )
        runs[name] = dict(
            encoder_sha256=sha(d / "encoder.pt"),
            encoder_parameters=sum(v.numel() for v in enc.values()),
            epochs=r["history"],
            seed=r["config"]["seed"],
            batch=r["config"]["batch"],
        )
        if name in ("video", "joint", "styled"):
            for extra in [""] if name == "video" else ["", "_mix", "_novel"]:
                runs[name]["physics" + extra] = read(d / ("physics" + extra + ".json"))
    source = ck(base / "joint" / "last.pt")
    for name in ("control", "styled"):
        alt = ck(base / name / "last.pt")
        assert source["config"] == {
            k: v
            for k, v in alt["config"].items()
            if k not in ["styled", "no_replay_gradient"]
        }
        assert all(torch.equal(alt[k], source[k]) for k in ["rng", "cuda"])
    rows = {}
    failures = {}
    for name, (net, start, n, count) in PANELS.items():
        table = {}
        for f in sorted((base / name).glob("*.json")):
            r = read(f)
            assert (r["first"], r["n"], r["model"], r["mode"]) == (
                start,
                n,
                runs[net]["encoder_sha256"],
                f.stem,
            )
            assert 0 <= r["success"] <= r["reach90"] <= n
            if "failures" in r:
                miss = {int(t["seed"]) for t in r["failures"]}
                assert len(miss) == n - r["success"]
                failures[name, f.stem] = miss
            table[f.stem] = {
                k: v
                for k, v in r.items()
                if k not in ("model", "first", "mode", "n", "failures")
            }
        assert len(table) == count, (name, len(table), count)
        rows[name] = dict(encoder=net, first=start, n=n, conditions=table)
    pairs = {}
    for a, b in [
        ("paired-v2", "paired-v3"),
        ("transfer", "video100"),
        ("paired-control", "paired-v5"),
        ("style-before", "style-after"),
    ]:
        assert PANELS[a][1:3] == PANELS[b][1:3]
        pair = {}
        for key in sorted(rows[a]["conditions"]):
            ca = failures[a, key]
            cb = failures[b, key]
            pair[key] = dict(
                gained=len(ca - cb),
                lost=len(cb - ca),
                both_failed=len(ca & cb),
                both_succeeded=PANELS[a][2] - len(ca | cb),
            )
        pairs[a + "__to__" + b] = pair
    with np.load(base / "clips.npz") as f:
        ids = f["seeds"]
        assert max(ids) < min(x[1] for x in PANELS.values())
        assert set(ids[ids % 10 == 0]).isdisjoint(ids[ids % 10 != 0])
        clips = dict(
            train=int((ids % 10 != 0).sum()), val=int((ids % 10 == 0).sum()), frames=7
        )
    codec = read(base / "styled" / "codec.json")
    assert codec["encoder"] == runs["styled"]["encoder_sha256"]
    result = dict(
        codec=codec,
        data=read(base / "data" / "complete.json"),
        clips=clips,
        matched_end_rng=True,
        runs=runs,
        panels=rows,
        paired_outcomes=pairs,
    )
    atomic_json(base / "results.json", result)
    print(
        "checked",
        len(rows),
        "panels and",
        sum(len(x["conditions"]) for x in rows.values()),
        "conditions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    collect(p.parse_args().folder)
