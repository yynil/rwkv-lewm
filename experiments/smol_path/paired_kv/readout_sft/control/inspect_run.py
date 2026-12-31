"""CPU-only independent SFT archive, RNG stream and per-episode validation."""

import os
import shutil
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parents[1]
fresh = here.parent
sys.path[:0] = [
    str(here),
    str(fresh / "rl_v4"),
    str(fresh / "rl_v3/dense"),
    str(fresh / "kv_v1"),
    str(fresh / "study_v2"),
    str(fresh / "periods_v1"),
    str(fresh.parent),
]

import paired_train as tr
import torch
import cadence
from checks import verify_report
from evaluate import summarize
from fit_readouts import check_state
from study20 import epoch_steps
from protocol import (
    ARMS,
    SEEDS,
    STAGES,
    FIXED,
    RESERVED,
    START_SHA,
    TAPS,
    Z_SHA,
    expected_spec,
    read,
    reference_rows,
    sha,
    validate_streams,
    verify_anchors,
)
from stops import stop, ROOT
from test_readouts import smoke

tr.torch = torch
torch.set_num_threads(1)
code = sha(here / "pinned.json")


def checkpoint(path, spec, rows, ref):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    check_state(ck, spec, tr.digest)
    n = ck["step"]
    assert n in set(FIXED) | {2} | epoch_steps(40000)
    validate_streams(ck["rows"], ref)
    assert ck["rows"] == rows[: len(ck["rows"])] and ck["rows"][-1]["step"] == n
    assert ck["opt"]["param_groups"][0]["lr"] == ck["rows"][-1]["lr"]
    return n, ck["sha"]


def check_panel(d, spec, tag, j, weight):
    r = read(d / f"{tag}-{j:05}.json")
    first = 1000 if tag == "eval" else 73000
    ref = read(fresh / f"rl4/g95/SFT-{spec['seed']}/{tag}-40000.json")
    verify_report(r, j, tag, False)
    cadence.verify_eval(r, d, spec, j, weight, first, False, deep=True)
    cadence.check_match(r, ref, same_policy=False)
    assert r["summary"] == summarize(r["rows"])
    for i, b in enumerate(r["blocks"]):
        receipt = read(d / "blocks" / f"{first}-{j:05}-{i}.json")
        assert receipt == dict(
            weight=weight, adaptive=False, spec=spec, stamp=b, rows=r["rows"][10 * i : 10 * (i + 1)]
        )
    return r


def archive(d):
    files = (
        "status.json",
        "curve.json",
        "test-status.json",
        "last.pt.pending",
        "restart-test.pt",
        "restart-test.pt.pending",
        "restart.json",
    )
    # Preserve every uncommitted training tail. Rollout archives are immutable in place.
    dest = ROOT / "interruptions" / f"{d.name}-{time.time_ns()}"
    dest.mkdir(parents=True)
    for name in files:
        f = d / name
        if f.exists():
            assert f.is_file() and not f.is_symlink()
            shutil.copyfile(f, dest / name)
            assert sha(f) == sha(dest / name)


def verify(arm, seed, test, prepare):
    stop()
    d = ROOT / f"{arm}-{seed}"
    spec = expected_spec(fresh, code, arm, seed)
    if not (d / "spec.json").exists():
        assert prepare and not test and (not d.exists() or not any(d.iterdir()))
        return
    assert read(d / "spec.json") == spec
    ref = reference_rows(fresh, seed)
    rows = read(d / "curve.json") if (d / "curve.json").exists() else []
    validate_streams(rows, ref)
    if prepare:
        archive(d)
    last = d / "last.pt"
    if not last.exists():
        assert prepare and not test and not any(d.glob("step-*.pt"))
        assert not any(d.glob("eval-*.json")) and not (d / "complete.json").exists()
        return
    restart = read(d / "restart.json")
    assert restart["initial"] == START_SHA and restart["replayed"] is True and restart["step"] == 2
    n, digest = checkpoint(last, spec, rows, ref)
    if n == 2:
        assert digest == restart["model"]
    if not prepare or test:
        assert len(rows) == len(ref) == 850 and n == 40000
        assert last.samefile(d / "step-40000.pt")
    assert {int(f.stem[5:]) for f in d.glob("step-*.pt")} <= {i for i in FIXED if i <= n}
    assert {int(f.stem[5:]) for f in d.glob("eval-*.json")} <= {i for i in FIXED if i <= n}
    assert {int(f.stem[4:]) for f in d.glob("new-*.json")} <= set(RESERVED)
    results = {}
    for j in RESERVED if test else FIXED:
        stop()
        if j > n:
            break
        f = d / f"step-{j:05}.pt"
        if not f.exists():
            assert prepare and j == n and not test and not (d / f"eval-{j:05}.json").exists()
            continue
        if j == n:
            assert f.samefile(last)
            weight = digest
        else:
            step, weight = checkpoint(f, spec, rows, ref)
            assert step == j
        tag = "new" if test else "eval"
        if not (d / f"{tag}-{j:05}.json").exists():
            assert prepare and (test or j == n)
            continue
        result = check_panel(d, spec, tag, j, weight)
        if test:
            assert weight == read(d / f"eval-{j:05}.json")["sha"]
        results[str(j)] = result["metrics" if test else "summary"]
    if test:
        receipt = d / "reserved.json"
        if not prepare or receipt.exists():
            assert len(results) == 2 and read(receipt) == dict(spec=spec, results=results)
            assert len(list((d / "blocks").glob("*.npz"))) == 100
            assert len(list((d / "blocks").glob("*.json"))) == 100
    elif not prepare or (d / "complete.json").exists():
        assert len(results) == 8
        assert read(d / "complete.json") == dict(
            step=n, stream=ref[-1]["stream"], sha=digest, spec=spec, scores=results
        )


def main(mode, stage):
    assert (
        __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    )
    stop()
    verify_anchors(fresh)
    if mode == "probe":
        assert stage == "parent" and not ROOT.exists()
        assert not torch.cuda.is_available()
        proof = read(here / "acceptance.json")
        assert proof["initial"] == START_SHA and len(proof["runs"]) == 8
        assert read(fresh / "kv1/history.json")["digest"] == TAPS
        assert (fresh / "expert-inputs.pt").is_file() and len(Z_SHA) == 64
        for seed in SEEDS:
            for a in ARMS:
                s = expected_spec(fresh, code, a, seed)
                assert s["initial"] == START_SHA
                trial = proof["runs"][f"{a}-{seed}"]
                assert (
                    trial["replay"] and trial["stream"] == reference_rows(fresh, seed)[0]["stream"]
                )
        smoke()
        print("CPU, manifests, anchors, source and control tests passed", flush=True)
        return
    assert stage in STAGES and mode in ("prepare", "audit")
    for arm in ARMS:
        verify(arm, int(stage[-4:]), stage.startswith("test"), mode == "prepare")
    print("Independent check", mode, stage, "OK", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
