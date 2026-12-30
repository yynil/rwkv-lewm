"""Validate extension receipts without exporting individual trials or model files."""

import math
import statistics

import torch

from study20 import boundaries, epoch_steps, sample_order
from study40 import END, MILESTONES, NEW_START, START, order_digest, rate
from study_report import MODELS, NAMES, SEEDS, check as check_original, read, validate_rows


def validate_trial(record, spec, step, first, anchors):
    assert record["spec"] == spec and record["step"] == step
    rows, blocks, summary = record["rows"], record["blocks"], record["summary"]
    validate_rows(rows, range(first, first + 100))
    assert len(blocks) == 10 and len(record["sha"]) == 64
    assert sum(row["steps"] for row in rows) == summary["steps"]
    assert sum(row["outside"] for row in rows) == summary["outside"]
    assert sum(row["success"] for row in rows) == summary["successes"]
    assert summary["n"] == 100 and summary["rate"] == summary["successes"] / 100
    assert math.isclose(statistics.mean(row["coverage"] for row in rows), summary["coverage"])
    z = 1.95996398454
    p = summary["rate"]
    mid = (p + z * z / 200) / (1 + z * z / 100)
    half = z * math.sqrt(p * (1 - p) / 100 + z * z / 40000) / (1 + z * z / 100)
    expected = [max(0, mid - half), min(1, mid + half)]
    assert all(
        math.isclose(x, y, abs_tol=1e-12) for x, y in zip(summary["ci95"], expected, strict=True)
    )
    for i, b in enumerate(blocks):
        key = b["start_sha"], b["first_noise_sha"]
        assert 1 <= b["calls"] <= 38 and all(len(x) == 64 for x in key)
        assert anchors.setdefault((first, i), key) == key


def verify_pair(traces, final):
    matched = {}
    for seed in SEEDS:
        a, b = (traces[f"{name}-{seed}"] for name in MODELS)
        shared = a.keys() & b.keys()
        assert shared and all(a[k] == b[k] for k in shared)
        matched[seed] = max(shared)
        if final:
            assert a == b and matched[seed] == END
    return matched


def verify_extension(base, current, spec, proof, source, expected_order):
    original = source["spec"]
    assert spec == dict(
        original,
        code=spec["code"],
        parent_code=original["code"],
        parent_order=original["order"],
        parent_sha=source["sha"],
        parent_stream=source["stream"],
        order=expected_order,
        steps=40000,
        start=20000,
        lr=2e-5,
        warmup=500,
        decay=19500,
        eval_steps=list(MILESTONES),
        new_starts=[73000, 73099],
        new_seed=73000,
        new_steps=[20000, 40000],
    )
    assert proof["initial"] == source["sha"] and proof["replayed"] and proof["step"] == 20001
    assert all(len(proof[k]) == 64 for k in ("model", "moments", "optimizer", "draws"))
    assert base == current[: len(base)] and base[-1]["stream"] == source["stream"]
    assert current[-1]["step"] <= END
    assert [r["step"] for r in current] == sorted(
        k for k in boundaries(END) if k <= current[-1]["step"]
    )
    last = START
    for r in current[len(base) :]:
        step = r["step"]
        assert 1 <= r["count"] == step - last <= 50
        assert math.isclose(r["lr"], rate(None, step - 1, END), rel_tol=1e-10)
        assert all(
            math.isfinite(r[k])
            for k in ("seconds", "lr", "grad", "clip", "peak_MiB", "loss", "max_grad")
        )
        assert 0 <= r["grad"] <= r["max_grad"] + 1e-5 and 0 <= r["clip"] <= 1
        assert r["loss"] >= 0 and r["seconds"] > 0 and r["peak_MiB"] > 0
        assert len(r["stream"]) == 64
        last = step


def check(parent, folder):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    _, original, trials, _, _, ok = check_original(parent)
    assert ok
    curves, traces, fixed, new, status = {}, {}, {}, {}, {}
    anchors, builds = {}, set()
    order = {s: sample_order(s, END) for s in SEEDS}
    supervised = (folder / "complete.json").exists()
    final = supervised or all((folder / name / "complete.json").is_file() for name in NAMES)
    for name in NAMES:
        path = folder / name
        spec = read(path / "spec.json")
        source = read(parent / name / "complete.json")
        proof = read(path / "restart.json")
        current = read(path / "curve.json")
        st = read(path / "status.json")
        builds.add(str(spec["code"]))
        sequence = order[spec["seed"]]
        assert spec["parent_order"] == order_digest(sequence[:START])
        verify_extension(original[name], current, spec, proof, source, order_digest(sequence))
        assert f"{st['model']}-{st['seed']}" == name
        assert st["checkpoint"] in epoch_steps(END) | set(MILESTONES) | {START}
        assert START <= st["checkpoint"] <= st["step"] <= END
        assert 0 <= st["evaluated"] <= 100
        curves[name] = current
        traces[name] = {r["step"]: r["stream"] for r in current if r["step"] >= START}
        status[name] = st
        fixed[name, START] = trials[name, START]
        validate_trial(fixed[name, START], source["spec"], START, 1000, anchors)
        for tag, steps, table, first in (
            ("eval", MILESTONES, fixed, 1000),
            ("new", (START, END), new, NEW_START),
        ):
            for step in steps:
                trial = path / f"{tag}-{step:05}.json"
                if not trial.exists():
                    assert not final
                    continue
                rec = read(trial)
                validate_trial(rec, spec, step, first, anchors)
                assert current[-1]["step"] >= step
                if tag == "new":
                    assert rec["sha"] == fixed[name, step]["sha"]
                table[name, step] = rec
        if final:
            done = read(path / "complete.json")
            assert st["phase"] == "complete" and st["checkpoint"] == done["step"] == END
            assert done["spec"] == spec and done["stream"] == traces[name][END]
            assert done["sha"] == fixed[name, END]["sha"]
            assert done["scores"] == {str(k): fixed[name, k]["summary"] for k in MILESTONES}
            assert done["new"] == {str(k): new[name, k]["summary"] for k in (START, END)}
    assert len(builds) == 1
    matched = verify_pair(traces, final)
    if new:
        assert len(fixed) == 20
        assert not (
            {anchors[1000, i][0] for i in range(10)} & {anchors[NEW_START, i][0] for i in range(10)}
        )
    if final:
        assert len(fixed) == 20 and len(new) == 8
    if supervised:
        result = read(folder / "complete.json")
        assert result["strict_pairs"] and result["steps"] == END
        assert set(result["completed"]) == set(NAMES)
        assert (result["fixed"], result["new"], result["episodes"]) == (1600, 800, 2400)
    return curves, status, fixed, new, matched, final
