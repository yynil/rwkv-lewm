"""Independent CPU replay of a raw archive and its signed, per-step reward ledger."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from reward import INTERVAL, WEIGHTS, Scale, score
from traces import replay


def check(pair):
    raw, ledger = pair
    with np.load(raw) as data, np.load(ledger) as audit:
        if str(audit["trajectory_sha"]) != sha256(raw.read_bytes()).hexdigest():
            raise ValueError(f"Trajectory does not match the reward ledger at {raw}")
        trace = dict(data)
        if int(trace["interval"]) != INTERVAL:
            raise ValueError("Wrong action interval")
        np.testing.assert_allclose(replay(trace, pixels=True), trace["state"], atol=1e-9, rtol=0)
        scale = Scale(**{k: float(audit[k]) for k in Scale.__dataclass_fields__})
        np.testing.assert_array_equal(audit["weights"], WEIGHTS)
        for key, value in score(trace, scale).items():
            np.testing.assert_allclose(audit[key], value, atol=2e-12, rtol=0)
        if "sampled" in trace:
            np.testing.assert_array_equal(trace["count"], audit["count"])
            np.testing.assert_array_equal(trace["binary"], audit["binary"])
            arr = trace["sampled"]
            np.testing.assert_allclose(
                trace["mu"] + float(trace["sigma"]) * trace["eta"], arr, atol=1e-6, rtol=0
            )
            mask = np.arange(INTERVAL)[None, None, :] < trace["count"][:, :, None]
            actual = arr * trace["action_scale"] + trace["action_offset"]
            np.testing.assert_allclose(
                actual.swapaxes(0, 1)[mask.swapaxes(0, 1)], trace["action"], atol=1e-4, rtol=0
            )
    return len(trace["seeds"]), len(trace["action"]), int(trace["hit"].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--source", choices=("raw", "recovered", "training"), default="raw")
    opts = parser.parse_args()
    paths = sorted((opts.root / opts.source).rglob("*.npz"))
    rejected = [p for p in paths if p.parent.name == "rejected"]
    if rejected:
        print("Quarantined sensor streams outside training", len(rejected))
    pairs = [
        (
            p,
            p.with_suffix(".credit.npz")
            if opts.source == "training"
            else opts.root / "scored" / p.relative_to(opts.root),
        )
        for p in paths
        if p not in rejected and not p.name.endswith(".credit.npz")
    ]
    if not pairs:
        raise ValueError("No trajectory archives")
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        totals = np.sum(list(pool.map(check, pairs)), axis=0)
    print(opts.source, "verified episodes, actions, successes", *totals)


if __name__ == "__main__":
    main()
