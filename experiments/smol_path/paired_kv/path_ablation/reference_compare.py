"""Quantify first-decision differences against archived clean SFT evaluations on a 4090."""
import os
from pathlib import Path

import numpy as np

from action_periods import digest
from cadence import decode
from run_paths import checksum, read
from verify_paths import PANELS, SEEDS, prefix, verify_file


def reference_checks(root, fresh, compare_outcomes=False):
    distances = []
    rows = []
    for first, subset in PANELS.items():
        by_start = []
        for seed in SEEDS:
            directory = Path(os.getenv("PUSHT_REFERENCE", root / "reference")) / f"SFT-{seed}"
            study = read(fresh / f"study2/Hybrid-{seed}/{subset}-40000.json")
            ref = read(directory / f"{subset}-40000.json")
            assert ref["step"] == study["step"] == 40000 and not ref["adaptive"]
            assert ref["sha"] == study["sha"]
            for block, stamp in enumerate(ref["blocks"]):
                for k in ("first_noise_sha", "first_plan_sha", "start_sha"):
                    assert study["blocks"][block][k] == stamp[k]
                path = directory / "blocks" / f"{first}-40000-{block}.npz"
                assert checksum(path) == stamp["archive_sha"]
                with np.load(path, allow_pickle=False) as z:
                    assert z["weight"].item() == study["sha"] and not z["adaptive"].item()
                    assert z["base_stream"].item() == stamp["base_stream"]
                    tr = {k: z[k] for k in ("seeds","lengths","action","coverage","state","hit")}
                    clock = np.arange(300)[None,:]
                    when = z["replans"]
                    np.testing.assert_array_equal(when, (clock%8 == 0) & (clock < tr["lengths"][:,None]))
                    archived = decode(tr, when)
                    assert archived == ref["rows"][10*block:10*(block+1)]
                    np.testing.assert_array_equal(tr["seeds"], first + 10*block + np.arange(10))
                    start = np.cumsum(np.r_[0,tr["lengths"][:-1]+1])
                    assert digest(z["rgb"][start],z["agent"][start]) == stamp["start_sha"]
                # The first plan is identical under full and reset locally. Use reset
                # to check the entire grid before the full rollouts finish.
                arm = "full" if compare_outcomes else "reset"
                item = verify_file(prefix(root,first,seed,block,arm),study,first,seed,block,arm)
                assert stamp["base_stream"] == item["record"]["base_stream"]
                for j, (a, b) in enumerate(zip(archived, item["record"]["rows"], strict=True)):
                    assert a["seed"] == b["seed"] and a["success"] == study["rows"][10*block+j]["success"]
                    offset = start[j] - j
                    assert a["steps"] >= 8 and b["steps"] >= 8
                    shift = tr["action"][offset:offset+8].astype(float) - item["plan"][j,:8]
                    distances.append(np.linalg.norm(shift, axis=1).mean())
                    by_start.append((a["success"], b["success"]))
        assert len(by_start) == 200
        if compare_outcomes:
            old, local = np.array(by_start).T
            rows.append((first, int(old.sum()), int(local.sum()), int((old != local).sum())))
    assert len(distances) == 400 and np.isfinite(distances).all()
    return np.array(distances), rows


def summary(root, fresh):
    shift, rows = reference_checks(root, fresh, True)
    lo, mid, hi = np.quantile(shift,[.25,.5,.75])
    return ["## Replaying the clean SFT control on another device", "",
            "The 4090 reference uses the archived fixed-period SFT evaluation from the "
            "[cadence study](../rl/dense/ablation/README.md). Weight hashes, starts, and the full flow noise "
            "banks agree. The differences below compare unmasked policies across runs. "
            "They are separate from the within-device interventions.", "",
            "| Starts | Archived 4090 | Local 3090 Ti | Changed outcomes |",
            "| --- | ---: | ---: | ---: |",
            *[f"| {first}–{first+99} | {a}/200 | {b}/200 | {n}/200 |" for first,a,b,n in rows], "",
            f"The median mean shift over the first eight XY commands is {mid:.3f} workspace units "
            f"(25th–75th percentile {lo:.3f}–{hi:.3f}). Small early differences can lead to distinct "
            "feedback trajectories. This check does not isolate their numerical cause.", ""]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    print("\n".join(summary(Path(os.environ["W"]), Path(os.environ["F"]))))
