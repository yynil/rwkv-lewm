"""One isolated process per policy, under the same four-GPU launch and disk guards."""

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "rl4"
REF = FRESH / "rl3"
sys.path.insert(0, str(FRESH / "rl_v2"))
import runtime
from design import JOBS, STAGES, TESTS, check_ref, read, select_lambda, sha, spec_for


def stop():
    runtime.stop()
    if any(os.path.lexists(p / "STOP") for p in (HERE, ROOT, REF, FRESH / "rl_v3")):
        raise RuntimeError("Paused")


def load_checked(actor, tr, ckpt, spec, j, expected):
    import rl_state
    import torch

    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    assert state["spec"] == spec and state["step"] == j == len(state["rows"])
    assert state["rows"] == read(ckpt.parent / "curve.json")[:j]
    assert state["fingerprint"] == rl_state.fingerprint(state, tr.digest)
    assert state["sha"] == expected
    assert all(o["step"].item() == j * 2 for o in state["optimizer"]["state"].values())
    params = actor.net.parameters_for_sft()
    assert list(params) == list(state["master"])
    with torch.no_grad():
        for k, t in params.items():
            assert state["master"][k].dtype == torch.float32 and state["master"][k].shape == t.shape
            t.copy_(state["master"][k])
    assert tr.digest(tr.saved_state(actor.net)) == expected


def run(rank, stage):
    stop()
    assert __debug__ and runtime.JOBS == JOBS and stage in STAGES and rank in range(4)
    check_ref(read(REF / "complete.json"))
    method, seed = JOBS[rank]
    name = f"{method}-{seed}"
    q, tr, actor, prior, parent = runtime.load(rank)
    sys.path[:0] = [str(HERE), str(FRESH / "rl_v3/dense")]
    import fit
    import rl_policy as rl
    import study20
    from action_periods import digest, validate_rows
    from cadence import Study, evaluate
    from reward import Scale
    from update import rl as update_rl

    base = REF / name
    ref = read(base / "spec.json")
    assert ref["method"] == method and ref["seed"] == seed and ref["parent_sha"] == parent
    assert ref["code"] == sha(FRESH / "rl_v3/pinned.json")
    assert update_rl is fit.rl is rl
    scale = Scale(**read(FRESH / "reward_v1/all.json")["scale"])
    assert ref == fit.spec_for(read(runtime.ROOT / name / "spec.json"), ref["code"], scale)
    code = sha(HERE / "pinned.json")
    if stage != "cadence":
        spec = spec_for(ref, code, stage)
        select_lambda(rl, stage)
        # Reference data here are the dense, fixed-period control, with all 96 draw streams.
        fit.run(
            q,
            tr,
            actor,
            prior,
            ROOT / stage / name,
            spec,
            stop,
            Study(study20),
            digest,
            validate_rows,
            reference=runtime.REFERENCE,
            terminal=REF,
            scale=scale,
        )
        assert rl.GAE_LAMBDA == spec["gae_lambda"]
        return

    def pair(source, run_name, tag, j, weight):
        original = read(source / f"{tag}-{j:05}.json")
        assert original["sha"] == weight and original["step"] == j
        assert original["spec"] == read(source / "spec.json")
        assert tr.digest(tr.saved_state(actor.net)) == weight
        for adaptive in (False, True):
            stop()
            folder = ROOT / ("adaptive" if adaptive else "g95") / run_name

            # SFT fixed and reserved splits use separate GPUs and distinct status files.
            def status(phase, index, n, folder=folder, tag=tag):
                q.tower.atomic(
                    folder / f"{tag}-status.json",
                    {"phase": phase, "step": index, "episodes": n, "time": time.time()},
                )

            spec = dict(original["spec"], evaluation_code=code)
            evaluate(
                q,
                actor,
                actor.net,
                folder,
                spec,
                j,
                weight,
                stop,
                status,
                validate_rows,
                held=tag == "new",
                adaptive=adaptive,
                match=original,
            )
            original = read(folder / f"{tag}-{j:05}.json")
            assert tr.digest(tr.saved_state(actor.net)) == weight

    pair(prior, f"SFT-{seed}", "eval" if method == "D" else "new", 40000, parent)
    for tag, j in TESTS:
        stop()
        weight = read(base / f"{tag}-{j:05}.json")["sha"]
        if tag == "eval":
            load_checked(actor, tr, base / f"step-{j:05}.pt", ref, j, weight)
        pair(base, name, tag, j, weight)


if __name__ == "__main__":
    i = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and i == int(os.environ["RANK"])
    run(i, sys.argv[1])
