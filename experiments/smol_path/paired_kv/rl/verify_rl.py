"""Check raw paired rollout and restart receipts before rendering any aggregate results."""

import sys
import json
from pathlib import Path
import math

import numpy as np
import rl_policy as rl
from rl_train import config, match_reference

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check40 import validate_trial
from study_report import read

SEEDS = (1000, 2000)
METHODS = ("PPO", "FPO")
JOBS = [(a, s) for s in SEEDS for a in METHODS]
NAMES = [f"{a}-{s}" for a, s in JOBS]


def check_row(row, *, binary=False):
    json.dumps(row, allow_nan=False)
    train = row["train"]
    assert train["n"] == rl.BATCH and train["rate"] == train["successes"] / rl.BATCH
    assert 0 <= train["rate"] <= 1 and 0 <= train["coverage"] <= 1.000001
    assert 0 <= train["outside"] <= train["steps"] <= rl.BATCH * rl.HORIZON
    assert 1 <= row["active"] <= rl.BATCH * rl.CALLS
    expected = (
        train["rate"] + 0.25 * train["coverage"] - 0.05 * train["steps"] / (rl.BATCH * rl.HORIZON)
    )
    if binary:
        assert row["mean_return"] == train["rate"]
        m = row["critic"]
        assert 0 <= m["brier"] <= 1 and 0 <= m["outside"] <= 1
        assert m["raw_mse"] + 1e-6 >= m["brier"]
        hist = np.array(m["bins"])
        assert hist.shape == (10, 3) and (hist >= 0).all()
        assert hist[:, 0].sum() == row["active"] and (hist[:, 1:] <= hist[:, :1]).all()
        assert all(len(bytes.fromhex(row[k])) == 32 for k in ("common_draws", "jitter"))
        np.testing.assert_allclose(
            hist[:, 1:].sum(0) / row["active"], [m["prediction"], m["outcome"]], atol=1e-5
        )
        assert all(x["critic_grad"] >= 0 for x in row["epochs"])
    else:
        assert math.isclose(row["mean_return"], expected, abs_tol=1e-6)
    assert all(
        len(bytes.fromhex(row[k])) == 32
        for k in ("stream", "commands", "rewards", "decisions", "sample")
    )
    assert len(row["epochs"]) == rl.PASSES and row["epochs"][0]["max_abs_log"] < 1e-4
    for x in row["epochs"]:
        assert 0 <= x["clip"] <= 1 and x["grad"] >= 0 and x["value_mse"] >= 0 and x["ratio"] > 0


def verify(source, root, *, reference=None):
    binary = reference is not None
    jobs = rl.D_JOBS if binary else JOBS
    methods = rl.SUCCESS_METHODS if binary else METHODS
    names = {f"{m}-{s}" for m, s in jobs}
    if binary:
        ref_curves, ref_evals, _, ref_done = verify(source, reference)
        assert ref_done
    assert __debug__ and read(source / "complete.json")["strict_pairs"]
    final = (root / "complete.json").exists()
    curves, evals, restored, proofs, anchors = {}, {}, {}, {}, {}
    code = set()
    for method, seed in jobs:
        name = f"{method}-{seed}"
        d = root / name
        old = source / f"Hybrid-{seed}"
        parent = read(old / "complete.json")
        assert parent["step"] == 40000
        for label, first in (("eval", 1000), ("new", 73000)):
            base = read(old / f"{label}-40000.json")
            validate_trial(base, read(old / "spec.json"), 40000, first, anchors)
            assert base["sha"] == parent["sha"]
            evals["SFT", seed, label, 0] = base
        curves[name] = []
        restored[name] = False
        if not (d / "spec.json").exists():
            assert not final
            continue
        spec = read(d / "spec.json")
        assert spec == config(seed, method, parent["sha"], spec["code"])
        code.add(spec["code"])
        if (d / "restart.json").exists():
            receipt = read(d / "restart.json")
            assert receipt["step"] == 1 and receipt["restored"] and receipt["sha"] != parent["sha"]
            restored[name] = True
        if (d / "curve.json").exists():
            rows = curves[name] = read(d / "curve.json")
            assert len(rows) <= rl.ITERS
            assert [row["step"] for row in rows] == list(range(1, len(rows) + 1))
            if rows:
                proof = read(d / "first.json")
                if binary:
                    if method == "D":
                        match_reference(reference, spec, proof, read(d / "precision.json"), read)
                    assert proof["mean_return"] == proof["train"]["rate"]
                    assert all(proof[k] == rows[0][k] for k in ("common_draws", "jitter"))
                else:
                    assert proof == proofs.setdefault(seed, proof)
                assert proof["parent"] == parent["sha"] and proof["code"] == spec["code"]
                assert all(
                    proof[k] == rows[0][k]
                    for k in (
                        "stream",
                        "sample",
                        "commands",
                        "normalized",
                        "rewards",
                        "decisions",
                        "mean_return",
                    )
                )
                assert proof["train"] == dict(
                    rows[0]["train"], coverage=float(np.float32(rows[0]["train"]["coverage"]))
                )
                raw = read(d / "precision.json")
                assert len(raw) == 32 and math.isclose(
                    np.mean(raw), rows[0]["train"]["coverage"], abs_tol=1e-12
                )
                np.testing.assert_allclose(
                    raw,
                    proofs.setdefault(("peaks", seed, method if binary else None), raw),
                    rtol=0,
                    atol=1e-12,
                )
            for row in rows:
                check_row(row, binary=binary)
                assert ("flat_group_fraction" in row) == (method == "FPO")
        if final:
            done = read(d / "complete.json")
            assert done["spec"] == spec and restored[name]
            assert done["step"] == len(curves[name]) == rl.ITERS
            assert done["episodes"] == rl.BATCH * rl.ITERS
            assert done["env_steps"] == sum(r["train"]["steps"] for r in curves[name])
        for tag, j, first in [("eval", k, 1000) for k in rl.EVALUATIONS] + [
            ("new", rl.ITERS, 73000)
        ]:
            path = d / f"{tag}-{j:05}.json"
            if not path.is_file():
                assert not final
                continue
            trial = read(path)
            validate_trial(trial, spec, j, first, anchors)
            assert len(curves[name]) >= j
            evals[method, seed, tag, j] = trial
            if tag == "new":
                assert trial["sha"] == evals[method, seed, "eval", j]["sha"]
            if final:
                assert trial["summary"] == (done["new"] if tag == "new" else done["scores"][str(j)])
                if j == rl.ITERS:
                    assert done["sha"] == trial["sha"]
    assert len(code) <= 1
    used = set()
    for seed in SEEDS:
        if binary:
            a, b = (curves[f"{m}-{seed}"] for m in methods)
            ref = ref_curves[f"FPO-{seed}"]
            assert all(x["stream"] == y["stream"] for x, y in zip(a, ref))
            assert all(x["stream"] != y["stream"] for x, y in zip(b, ref))
            assert all(x["jitter"] != y["jitter"] for x, y in zip(a, b))
        field = "common_draws" if binary else "stream"
        streams = [[r[field] for r in curves[f"{m}-{seed}"]] for m in methods]
        assert all(x == y for x, y in zip(*streams))
        longer = max(streams, key=len)
        assert len(set(longer)) == len(longer) and used.isdisjoint(longer)
        used.update(longer)
    if final:
        receipt = read(root / "complete.json")
        assert receipt["strict_pairs"] and set(receipt["completed"]) == names
        assert (
            receipt["episodes"] == 2000 and receipt["train_episodes"] == 12288 and len(evals) == 24
        )
    if binary:
        evals.update(ref_evals)
    return curves, evals, restored, final


def deltas(evals, tag, j, *, binary=False):
    """Resample shared starts, keeping both fits of the same scene together."""
    data = {}
    for method in ("SFT", *METHODS, *rl.SUCCESS_METHODS):
        step = 0 if method == "SFT" else j
        keys = [(method, s, tag, step) for s in SEEDS]
        if all(k in evals for k in keys):
            groups = [evals[k]["rows"] for k in keys]
            assert [r["seed"] for r in groups[0]] == [r["seed"] for r in groups[1]]
            data[method] = np.array(
                [[[r["success"], r["coverage"]] for r in group] for group in groups]
            ).mean(0)
    rng = np.random.default_rng(47021)
    ix = rng.integers(0, 100, size=(20000, 100))
    contrasts = (
        (("D", "SFT"), ("D", "FPO"), ("D", "PPO"), ("Drep", "SFT"))
        if binary
        else (("PPO", "SFT"), ("FPO", "SFT"), ("FPO", "PPO"))
    )
    for a, b in contrasts:
        if a in data and b in data:
            diff = (data[a] - data[b]) * 100
            low, high = np.quantile(diff[ix].mean(1), [0.025, 0.975], axis=0)
            yield a, b, diff.mean(0), low, high
