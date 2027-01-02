"""Check experiment identities and paired seed ranges, export aggregates only."""

from pathlib import Path
import argparse
import json
import torch
import numpy as np
from bank import sha, atomic_json


def read(f):
    return json.loads(f.read_text())


def main(root, rgb):
    ckpt = {}
    curves = {}
    weights = {}
    for name in ("ordinary", "direct", "regroup", "multi", "wide"):
        file = root / name / "last.pt"
        weights[name] = sha(file)
        ckpt[name] = ck = torch.load(file, weights_only=True, map_location="cpu")
        steps = ck["history"]
        assert steps == read(root / name / "epochs.json")
        curves[name] = [
            r
            for r in steps
            if len(steps) == 4 or r["epoch"] % 10 == 0 or r["epoch"] == 1
        ]
        if name in ("wide", "multi"):
            assert steps[-1]["steps"] == 2048
            assert ck["config"]["base"] == weights["direct"]
        else:
            assert steps[-1]["steps"] == 11520
            assert ck["config"]["base"] == sha(rgb / "styled/last.pt")
        if name != "regroup":
            q = read(root / name / "query.json")
            assert q["model"] == weights[name] and q["effect"] == sha(
                root / name / "effect.npy"
            )
    for a, b in [("ordinary", "direct"), ("direct", "regroup"), ("multi", "wide")]:
        assert all(torch.equal(ckpt[a][k], ckpt[b][k]) for k in ("rng", "cuda"))
    with np.load(root / "branch.npz") as ds:
        assert len(ds["world"]) == 26624 and ds["val"].sum() == 2048
        assert (ds["world"][:, :, :3] == ds["world"][:, 0:1, :3]).all()
        assert (ds["cmd"][:, :, :2] == ds["cmd"][:, 0:1, :2]).all()
    source = read(rgb / "styled/physics.json")
    measurements = dict(
        original=dict(moving=source["interventions"]["moving"]["video"])
    )
    for name in ("ordinary", "regroup", "direct", "multi"):
        data = read(root / name / "physics.json")
        assert data["sha"] == weights[name]
        measurements[name] = {k: v["video"] for k, v in data["probe"].items()}
        measurements[name]["held"] = data["forecast"]
    paired = {}
    for name in ("multi", "wide"):
        paired[name] = read(root / name / "pair_metrics.json")
        assert paired[name]["model"] == weights[name]
    twins = {
        k: read(root / (k + "_twins.json"))
        for k in ["original", "ordinary", "regroup", "direct", "multi", "dual", "wide"]
    }
    tests = root / "tests"
    closed = {}
    misses = {}

    def add(label, model, start, n, modes, kind):
        for scene in modes.split():
            v = read(tests / label / (scene + ".json"))
            assert (v["first"], v["n"], v["model"], v["mode"]) == (
                start,
                n,
                weights[model],
                scene,
            )
            assert v.get("planner", kind) == kind
            v["planner"] = kind
            ids = {row["seed"] for row in v.pop("failures")}
            assert n - len(ids) == v["success"] and all(
                start <= i < start + n for i in ids
            )
            key = label + "/" + scene
            misses[key] = ids
            closed[key] = v

    for name, base, n in [("rules", 49000000, 1000), ("new-rules", 51000000, 500)]:
        v = read(tests / (name + ".json"))
        assert (v["first"], v["n"]) == (base, n)
        closed[name] = v
        assert v["success"] == n
        misses[name] = set()
    for name in ["ordinary", "direct"]:
        add(name, name, 49000000, 100, "stock video_moving video_mix", "online")
    for label, model, mode in [
        ("direct1k", "direct", "online"),
        ("direct-late1k", "direct", "late"),
        ("multi-native", "multi", "late"),
    ]:
        add(label, model, 49000000, 1000, "stock", mode)
    for label, model in [("new-native", "multi"), ("wide-native", "wide")]:
        add(label, model, 51000000, 500, "stock", "late")
    add("single1k", "multi", 50000000, 1000, "moving_one mix_one", "late")
    add("dual1k", "multi", 50000000, 1000, "moving_two mix_two", "late")
    add(
        "dual",
        "multi",
        50000000,
        100,
        "moving_one moving_two mix_one mix_two novel_one novel_two mix_onedrop mix_twodrop unseen_one unseen_two",
        "late",
    )
    for label in ["table", "shuffle"]:
        add(label, "multi", 50000000, 100, "mix_two", label)
    add("widedev", "wide", 50000000, 100, "moving_two mix_two unseen_two", "late")
    for label, model, mode in [
        ("fresh", "multi", "late"),
        ("fresh-wide", "wide", "late"),
        ("fresh-table", "wide", "table"),
    ]:
        add(label, model, 51000000, 500, "moving_two mix_two unseen_two", mode)
    pairs = []

    def compare(a, b):
        x, y = closed[a], closed[b]
        assert x["n"] == y["n"] and x["first"] == y["first"]
        ma, mb = misses[a], misses[b]
        pairs.append(
            dict(
                before=a,
                after=b,
                n=x["n"],
                both_success=x["n"] - len(ma | mb),
                gain=len(ma - mb),
                loss=len(mb - ma),
                both_failed=len(ma & mb),
            )
        )

    for mode in ("stock", "video_moving", "video_mix"):
        compare("ordinary/" + mode, "direct/" + mode)
    compare("direct1k/stock", "direct-late1k/stock")
    for kind in ("moving", "mix"):
        compare(f"single1k/{kind}_one", f"dual1k/{kind}_two")
    for kind in ("moving", "mix", "unseen"):
        compare(f"fresh/{kind}_two", f"fresh-wide/{kind}_two")
        compare(f"fresh-wide/{kind}_two", f"fresh-table/{kind}_two")
    for name in ("table", "shuffle"):
        compare("dual/mix_two", name + "/mix_two")
    checks = read(root / "audit.json")
    for name in ("dual", "steep"):
        f = read(root / (name + ".json"))
        assert f["video"] == sha(root / (name + ".mp4"))
        assert f["model"] == weights["multi" if name == "dual" else "wide"]
    out = dict(
        weights=weights,
        branch_sha=sha(root / "branch.npz"),
        source=sha(rgb / "styled/last.pt"),
        training=curves,
        original_demos=checks,
        single_camera=measurements,
        pair_physics=paired,
        opposite_turns=twins,
        closed_loop=closed,
        paired_counts=pairs,
    )
    atomic_json(root / "results.json", out)
    print(len(closed), "completed panels")
    for row in pairs:
        print(row["before"], row["after"], row["gain"], row["loss"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "rgb"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
