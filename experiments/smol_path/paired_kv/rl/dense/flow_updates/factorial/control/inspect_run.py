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
    str(fresh / "rl_v6"),
    str(fresh / "readout_v2"),
    str(fresh / "rl_v4"),
    str(fresh / "rl_v2"),
    str(fresh / "rl_v3/dense"),
    str(fresh / "kv_v1"),
    str(fresh / "study_v2"),
    str(fresh / "periods_v1"),
    str(fresh.parent),
]
import paired_train as tr
import rl_state
import torch
from design import NAMES, TESTS, read, sha
from factor_protocol import (
    small_keys,
    STAGES,
    audit_one,
    check_previous,
    make_spec,
    check_streams,
    verify_stage,
)
from train_factor import REF, ROOT, stop

tr.torch = torch
code = sha(here / "pinned.json")


def checkpoint(d, j=None):
    f = d / "last.pt" if j is None else d / f"step-{j:05}.pt"
    state = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
    n = state["step"]
    assert n in rl_state.SAVE and (j is None or j == n)
    assert state["spec"] == read(d / "spec.json")
    spec = state["spec"]
    assert not state["value"]
    assert (
        len(state["optimizer"]["state"])
        == len(state["optimizer"]["param_groups"][0]["params"])
        == spec["optimizer_tensors"]
    )
    keys = small_keys()
    native = {k: (v if k in keys else v.bfloat16()) for k, v in state["master"].items()}
    assert tr.digest(native) == state["sha"]
    if spec["freeze_body"]:
        parent = torch.load(
            fresh / "study2" / ("Hybrid-" + str(spec["seed"])) / "step-40000.pt",
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        assert parent["sha"] == spec["parent_sha"] == tr.digest(parent["model"])
        assert all(
            torch.equal(v, parent["model"][k].float())
            for k, v in state["master"].items()
            if k not in keys
        )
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
    if stage == "vision":
        for d in root.glob("E-*"):
            assert not d.is_symlink()
            for f in d.iterdir():
                if f.is_file() and (
                    f.suffix in {".json", ".pending"} or f.name == "restart-test.pt"
                ):
                    dest = backup / f.relative_to(ROOT)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
                    assert sha(f) == sha(dest)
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


def main(mode, stage):
    assert __debug__ and not torch.cuda.is_available()
    stop()
    if mode == "probe":
        from test_factors import check
        import train_factor, train_vision, cadence, study20
        from factor_protocol import verify_rows

        assert cadence.Study(study20).evaluate is cadence.evaluate
        assert train_factor.ROOT == train_vision.ROOT == ROOT
        check()
        receipt = read(here / "acceptance.json")
        assert receipt["vision"]["replay"] and receipt["vision"]["episodes"] == 10
        assert receipt["vision"]["tower_changed"] and receipt["vision"]["grad"] > 0
        rows = receipt["rl"]
        assert rows["full50"] == rows["original"]
        for j in ("50", "8"):
            base = rows["full" + j]
            locked = rows["frozen" + j]
            assert base["steps"] == locked["steps"] == 2
            assert base["delta"]["body"] > 0 and locked["delta"]["body"] == 0
            assert locked["delta"]["small"] > 0 and locked["optimizer_tensors"] == 26
            assert base["first"]["loss"] == locked["first"]["loss"]
        for name in NAMES:
            for arm in STAGES:
                make_spec(read(REF / name / "spec.json"), code, arm)
                if arm == STAGES[0]:
                    verify_rows(fresh, arm, name, [])
        print(
            "CPU imports, paired evidence, gradient retention and prefix tests passed", flush=True
        )
        return
    check_previous(fresh)
    assert stage in (*STAGES, "vision")
    if mode == "prepare":
        return prepare(stage)
    assert mode == "audit"
    if stage == "vision":
        from vision_spec import verify

        print(
            "Verified E",
            verify(fresh, code, read(here / "acceptance.json")["vision"], final=True, deep=True),
            flush=True,
        )
        return
    result = verify_stage(fresh, stage, code, final=True, deep=True)
    for name in NAMES:
        for tag, j in TESTS:
            stop()
            if tag == "eval":
                assert checkpoint(ROOT / stage / name, j) == j
    print("Verified", stage, result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
