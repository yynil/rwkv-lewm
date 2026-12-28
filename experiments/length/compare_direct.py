"""Matched Direct comparisons at epoch 10 from the same validation routine."""

import argparse
import json
from pathlib import Path

import numpy as np
from pairing import batches, check_config


def read(file):
    return json.loads(file.read_text())


def cases(root, arm):
    scores = read(root / f"direct-10-{arm}.json")
    assert scores["mode"] == "carry"
    rows = scores["rows"]
    assert len(rows) == 111 and all(type(r["success"]) is bool for r in rows)
    ids = [(r["family"], r["index"]) for r in rows]
    assert len(set(ids)) == 111
    families, counts = np.unique([f for f, i in ids], return_counts=True)
    assert len(families) == 37 and (counts == 3).all()
    result = np.array([int(r["success"]) for r in rows])
    assert np.isclose(result.mean(), scores["means"]["success"])
    return ids, result


def compare(whole, capped, cap):
    check_config(read(whole / "config.json"), read(capped / "config.json"), cap)
    assert batches(whole / "train.jsonl") == batches(capped / "train.jsonl")
    assert read(capped / "complete.json")["steps"] == 1170
    panels = {}
    reference = calibration = None
    for label, path in [(str(cap), capped), ("Whole", whole)]:
        panel = panels[label] = {}
        for arm in ("Full", "RWKV", "Hybrid"):
            ids, outcomes = cases(path, arm)
            v = read(path / f"val-10-{arm}-cal.json")
            if reference is None:
                reference = ids
                calibration = v["train_probe_hash"]
            assert ids == reference and calibration == v["train_probe_hash"]
            assert v["arm"] == arm and v["epoch"] == 10 and v["bn"] == "cal"
            assert v["carry"]["n"] == 396021 and v["calibration_windows"] == 8192
            panel[arm] = outcomes, v["carry"]

    print(f"# PushT Direct at epoch 10 · {cap} steps and whole episodes\n")
    print(
        "All six rows use the same per-epoch Direct evaluation with continuous inference and train-only BN calibration. Training order, batch sizes, counts, calibration indices and the 111 ordered cases match. These goal-image cases differ from the fixed-goal V3 benchmark.\n"
    )
    print(
        "| Training history | Backbone | Successes /111 | Success | Carry MSE | Improvement over persistence | Block error (px) |"
    )
    print("|---|---|---:|---:|---:|---:|---:|")
    for label, panel in panels.items():
        for arm, (hits, v) in panel.items():
            improvement = 1 - v["mse"] / v["persistence"]
            print(
                f"| {label} | {arm} | {hits.sum()} | {hits.mean():.1%} | {v['mse']:.5f} | {improvement:.1%} | {v['block_px']:.2f} |"
            )

    print("\n## Paired success differences\n")
    print(
        "Gained and lost count matched cases that switched outcome for the first model relative to the second. Differences and pointwise 95% intervals use percentage points. The last row measures how the Hybrid advantage over RWKV changes with training history.\n"
    )
    print("| First minus second | Gained | Lost | Difference | 95% interval |")
    print("|---|---:|---:|---:|---:|")
    family = np.unique([f for f, i in reference], return_inverse=True)[1]
    draws = np.random.default_rng(3072).integers(0, 37, size=(5000, 37))

    def report(name, delta, interaction=False):
        by_family = np.bincount(family, weights=delta) / 3
        lower, upper = np.quantile(by_family[draws].mean(axis=1) * 100, [0.025, 0.975])
        flips = "— | —" if interaction else f"{(delta > 0).sum()} | {(delta < 0).sum()}"
        print(f"| {name} | {flips} | {delta.mean() * 100:+.2f} | [{lower:+.2f}, {upper:+.2f}] |")

    differences = []
    for label, panel in panels.items():
        for a, b in [("Hybrid", "Full"), ("Hybrid", "RWKV"), ("RWKV", "Full")]:
            report(f"{label} · {a} − {b}", panel[a][0] - panel[b][0])
        differences.append(panel["Hybrid"][0] - panel["RWKV"][0])
    report(f"Hybrid − RWKV, {cap} minus whole", differences[0] - differences[1], True)
    print(
        "\nThese exploratory comparisons use 5,000 shared bootstrap draws of 37 start families, keeping all three cases in a family together. Intervals omit training seed and GPU variation and have no multiple-comparison correction. Training used one seed on different devices. The whole-episode run shares the same dataset and contains up to 49 steps. Its separate final controller benchmark uses a different evaluation pass. This comparison uses the matched epoch-10 files throughout."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("whole", type=Path)
    p.add_argument("capped", type=Path)
    p.add_argument("--cap", type=int, choices=(8, 16), default=16)
    args = p.parse_args()
    compare(args.whole, args.capped, args.cap)
