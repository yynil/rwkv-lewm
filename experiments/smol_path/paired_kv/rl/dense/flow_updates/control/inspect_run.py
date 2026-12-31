"""CPU checks under Landlock. A resume must preserve every uncommitted sample."""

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
    str(fresh / "rl_v2"),
    str(fresh / "rl_v3/dense"),
    str(fresh / "kv_v1"),
    str(fresh / "study_v2"),
    str(fresh / "periods_v1"),
]
import numpy as np
import paired_train as tr
import rl_state
import torch
from design import NAMES, TESTS, read, sha, verify_credit
from flow_protocol import STAGES, audit_one, check_previous, make_spec, check_streams, verify_stage
from train_flows import REF, ROOT, stop

tr.torch = torch
code = sha(here / "pinned.json")


def checkpoint(d, j=None):
    f = d / "last.pt" if j is None else d / f"step-{j:05}.pt"
    state = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
    n = state["step"]
    assert n in rl_state.SAVE and (j is None or j == n)
    assert state["spec"] == read(d / "spec.json")
    assert bool(state["value"]) == (state["spec"]["cell"] == "D")
    assert len(state["optimizer"]["param_groups"]) == 1 + int(bool(state["value"]))
    assert len(state["master"]) == 155
    assert all(torch.isfinite(w).all() for w in state["master"].values())
    assert state["rows"] == read(d / "curve.json")[:n] and len(state["rows"]) == n
    assert state["fingerprint"] == rl_state.fingerprint(state, tr.digest)
    assert all(x["step"].item() == n * 2 for x in state["optimizer"]["state"].values())
    if j is not None:
        assert read(d / f"eval-{j:05}.json")["sha"] == state["sha"]
        if n == 96:
            assert (d / "last.pt").samefile(f) and read(d / "complete.json")["sha"] == state["sha"]
    return n


def prepare(stage):
    # Called only by an explicit guarded resume after checking the previous run.
    root = ROOT / stage
    backup = here / "uncommitted" / str(time.time_ns())
    planned = []
    if stage in STAGES:
        for name in NAMES:
            d = root / name
            if not d.exists():
                continue
            assert not d.is_symlink()
            if (d / "spec.json").exists():
                assert read(d / "spec.json") == make_spec(
                    read(REF / name / "spec.json"), code, stage
                )
            n = checkpoint(d) if (d / "last.pt").exists() else 0
            rows = read(d / "curve.json") if (d / "curve.json").exists() else []
            check_streams(stage, rows[:n], read(REF / name / "curve.json"))
            raw = root / "training" / name
            assert not raw.is_symlink()
            for row in rows[:n]:
                audit_one(raw, row, stage, read(d / "spec.json"))
                f = raw / f"round-{row['step']:05d}.npz"
                assert (
                    sha(f) == row["trajectory_sha"]
                    and sha(f.with_suffix(".credit.npz")) == row["credit_sha"]
                )
            for f in d.glob("step-*.pt"):
                assert int(f.stem[5:]) <= n
            planned.extend(f for f in raw.glob("round-*.npz") if int(f.name[6:11]) > n)
            planned.extend(raw.glob("tmp*"))
            planned.extend(d.glob("last.pending*"))
            for f in d.glob("*.json"):
                dest = backup / f.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
    for variant in (stage,):
        for raw in (ROOT / variant).glob("*/blocks/*.npz"):
            if not raw.with_suffix(".json").exists():
                planned.append(raw)
    stop()
    for src in planned:
        assert src.is_file() and not src.is_symlink()
        dest = backup / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        assert not dest.exists()
        os.rename(src, dest)
        for d in [src.parent, dest.parent]:
            fd = os.open(d, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    print("Preserved uncommitted files", len(planned), flush=True)


def reference(mode):
    import json

    from flow_protocol import motion

    records = {}
    for name in NAMES:
        results = []
        for r in read(REF / name / "curve.json"):
            stop()
            source = REF / "training" / name / f"round-{r['step']:05d}.npz"
            ledger = source.with_suffix(".credit.npz")
            assert sha(source) == r["trajectory_sha"] and sha(ledger) == r["credit_sha"]
            with np.load(source) as trace, np.load(ledger) as credit:
                verify_credit(credit, 0.95)
                assert str(credit["trajectory_sha"]) == r["trajectory_sha"]
                m = motion({k: trace[k] for k in ("lengths", "state", "hit")})
                assert (
                    m["successes"] == r["safety"]["converted"]
                    and m["reach90"] == r["safety"]["peak90"]
                )
                results.append({"step": r["step"], "motion": m})
        records[name] = results
        assert len(results) == 96
    dest = ROOT / "control.json"
    if dest.exists():
        assert read(dest) == records
    else:
        assert mode != "audit"
        tmp = dest.with_suffix(f".{time.time_ns()}.tmp")
        with tmp.open("x") as h:
            json.dump(records, h, allow_nan=False)
            h.flush()
            os.fsync(h.fileno())
        os.link(tmp, dest)
        tmp.unlink()
        fd = os.open(ROOT, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print("Verified original 384 control ledgers and timing metrics", flush=True)


def main(mode, stage):
    assert __debug__ and not torch.cuda.is_available()
    stop()
    if mode == "probe":
        import improve, fit, study20, cadence, rl_policy, replay, update
        from test_flows import check

        check()
        assert cadence.Study(study20).evaluate is cadence.evaluate
        assert update.rl is fit.rl is rl_policy
        before = rl_policy.Learner
        for arm in STAGES:
            with improve.install(fit, arm, None if arm == "D" else object()):
                assert fit.apply_record is not update.apply_record
                assert (rl_policy.Learner is before) == (arm == "D")
            assert fit.apply_record is update.apply_record and rl_policy.Learner is before
        for name in NAMES:
            stream, seed = name.split("-")
            for j in (1, 96):
                file = REF / "training" / name / f"round-{j:05d}.npz"
                row = read(REF / name / "curve.json")[j - 1]
                assert sha(file) == row["trajectory_sha"]
                with np.load(file, allow_pickle=False) as old:
                    replay.check_archive(old, int(seed), j, stream)
                    for arm in ("B", "C"):
                        fields, info = replay.evidence(
                            arm, int(seed), j, old["hit"], old["hit"], sha(file)
                        )
                        assert info["positive"] <= row["train"]["successes"]
            print("Verified replay training sources", name, flush=True)
        assert sha(fresh / "kv1/taps.pt") == replay.TAPS
        print("CPU import, replay, positive weights, ratio and gradient probes passed", flush=True)
        return
    check_previous(fresh)
    if stage == "reference":
        return reference(mode)
    assert stage in STAGES
    if mode == "prepare":
        return prepare(stage)
    assert mode == "audit"
    result = verify_stage(fresh, stage, code, final=True, deep=True)
    for name in NAMES:
        for tag, j in TESTS:
            stop()
            if tag == "eval":
                assert checkpoint(ROOT / stage / name, j) == j
    print("Verified", stage, result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
