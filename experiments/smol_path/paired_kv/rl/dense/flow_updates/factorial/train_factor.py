"""Each worker owns one of the four original D streams. Resume within a cell only."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "rl7"
REF = FRESH / "rl3"
PRIOR = FRESH / "rl4"
sys.path[:0] = [str(HERE), str(FRESH / "rl_v6"), str(FRESH / "rl_v2"), str(FRESH / "rl_v4")]

# isort: split
import runtime
from design import JOBS, read, sha
from factor_protocol import STAGES, check_previous, make_spec


def stop():
    runtime.stop()
    for p in (
        HERE,
        FRESH / "rl6",
        FRESH / "rl_v6",
        ROOT / "vision",
        *(FRESH / "rl6" / s for s in "BCD"),
        *(FRESH / "readouts1" / f"{a}-{s}" for a in "ABCD" for s in (1000, 2000)),
        *(ROOT / "vision" / f"E-{s}" for s in (1000, 2000)),
        ROOT,
        REF,
        PRIOR,
        FRESH / "rl_v3",
        FRESH / "rl_v4",
        FRESH / "rl_v5",
        FRESH / "rl5",
        FRESH / "readout_v1",
        FRESH / "readout_v2",
        FRESH / "readouts1",
        FRESH / "paired_masks_v1",
        *(ROOT / s / f"{m}-{k}" for s in STAGES for m, k in JOBS),
        *(ROOT / s for s in STAGES),
        *(PRIOR / s for s in ("cadence", "g80", "g50")),
    ):
        if os.path.lexists(p / "STOP"):
            raise RuntimeError("Paused")
        if p.is_symlink():
            raise RuntimeError("Unsafe path")


def run(rank, stage):
    stop()
    assert __debug__ and runtime.JOBS == JOBS and rank in range(4) and stage in STAGES
    assert read(ROOT / "predecessor.json") == dict(
        code=sha(HERE / "pinned.json"), parent=check_previous(FRESH), audit=True
    )
    method, seed = JOBS[rank]
    name = f"{method}-{seed}"
    q, tr, actor, prior, parent = runtime.load(rank)
    sys.path[:0] = [str(HERE), str(FRESH / "rl_v3/dense"), str(FRESH / "rl_v4")]
    import fit
    import rl_policy as rl
    import study20
    from action_periods import digest, validate_rows
    from cadence import Study
    from factors import install
    from replay import load_demos
    from reward import Scale

    ref = read(REF / name / "spec.json")
    assert ref["method"] == method and ref["seed"] == seed and ref["parent_sha"] == parent
    assert ref["code"] == sha(FRESH / "rl_v3/pinned.json")
    scale = Scale(**read(FRESH / "reward_v1/all.json")["scale"])
    assert ref == fit.spec_for(read(runtime.ROOT / name / "spec.json"), ref["code"], scale)
    spec = make_spec(ref, sha(HERE / "pinned.json"), stage)
    demos = load_demos(q, FRESH / "kv1")
    with install(fit, stage, demos):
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
    assert rl.GAE_LAMBDA == 0.95


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and rank == int(os.environ["RANK"])
    run(rank, sys.argv[1])
