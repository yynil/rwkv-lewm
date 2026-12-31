"""Calibrate once, audit clean and exploratory traces, retain per-step signed scores."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from reward import INTERVAL, WEIGHTS, fit_scale, score, unpack
from sft_traces import SPLITS
from traces import save_once


def verified_splits(root):
    files = {}
    parents = {}
    for key, first in SPLITS.items():
        paths = []
        for begin in range(first, first + 100, 10):
            pairing = set()
            for seed in (1000, 2000):
                path = root / "raw" / key / str(seed) / f"{begin}.npz"
                with np.load(path) as rec:
                    np.testing.assert_array_equal(rec["seeds"], np.arange(begin, begin + 10))
                    parent = str(rec["parent_sha"])
                    pairing.add((str(rec["initial"]), str(rec["noise"])))
                    if (
                        int(rec["sft_seed"]) != seed
                        or parents.setdefault(seed, parent) != parent
                        or float(rec["jitter"]) != 0
                        or int(rec["flow_seed"]) != first
                        or int(rec["interval"]) != INTERVAL
                        or int(rec["plan"]) != 50
                    ):
                        raise ValueError("Unexpected SFT lineage or sampling settings")
                paths.append(path)
            if len(pairing) != 1:
                raise ValueError("Unpaired initial states or noise")
        files[key] = paths
    if len(set(parents.values())) != 2:
        raise ValueError("Expected two distinct SFT parents")
    return files


def calibrate(files):
    successes = []
    for path in files["fit"]:
        with np.load(path) as rec:
            successes.extend(s for s, hit in zip(unpack(rec), rec["hit"], strict=True) if hit)
    return fit_scale(successes)


def audit(paths, scale, root):
    episodes, decisions, peaks, ok = 0, 0, [], []
    steps = 0
    interim, no_overlap, close = [], [], []
    worst = 0.0
    early_backslides = []
    high_backslides = []
    for path in paths:
        with np.load(path) as rec:
            data = score(rec, scale)
            if "count" in rec:
                for k in ("count", "binary"):
                    np.testing.assert_array_equal(rec[k], data[k])
            shaped_path = root / "scored" / path.relative_to(root)
            save_once(
                shaped_path,
                **data,
                trajectory_sha=sha256(path.read_bytes()).hexdigest(),
                weights=WEIGHTS,
                **asdict(scale),
            )
            for i, s in enumerate(unpack(rec)):
                n = len(s) - 1
                k = (n + INTERVAL - 1) // INTERVAL
                r = data["reward"][:k, i]
                success = bool(rec["hit"][i])
                ok.append(success)
                peaks.append(s[1:, 8].max())
                episodes += 1
                steps += n
                decisions += k
                worst = max(worst, abs(r.sum() + data["baseline"][0, i] - success))
                if (r.sum() > 0) != success:
                    raise ValueError("Episode ranking violated")
                # Exclude terminal settlements when measuring process signal.
                c = s[:-1:INTERVAL, 8]
                interim.extend(r[:-1])
                for t, (v, a, b) in enumerate(zip(r[:-1], c[:-1], c[1:], strict=True)):
                    if s[t * INTERVAL : (t + 1) * INTERVAL + 1, 8].max() == 0:
                        no_overlap.append(v)
                    if a >= 0.9:
                        close.append(v)
                    if b < a - 0.001:
                        (high_backslides if a >= 0.90 else early_backslides).append(v)

    def counts(vals):
        x = np.asarray(vals)
        return {
            "total": len(x),
            "positive": int((x > 1e-3).sum()),
            "negative": int((x < -1e-3).sum()),
        }

    return {
        "episodes": episodes,
        "steps": steps,
        "successes": sum(ok),
        "reached90": int((np.array(peaks) >= 0.90).sum()),
        "decisions": decisions,
        "process": counts(interim),
        "no_overlap": counts(no_overlap),
        "near": counts(close),
        "retreat": counts(early_backslides),
        "retreat90": counts(high_backslides),
        "max_balance_error": float(worst),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--recovered", action="store_true")
    opts = parser.parse_args()
    root = opts.root
    files = verified_splits(root)
    scale = calibrate(files)
    if opts.recovered:
        for method in ("D", "Drep"):
            files[method] = [
                root / "recovered" / f"{method}-{s}" / f"round-{j:05d}.npz"
                for s in (1000, 2000)
                for j in (1, 25, 49, 73)
            ]
    print(
        json.dumps(
            dict(
                scale=asdict(scale),
                power=scale.power,
                weights=WEIGHTS,
                **{k: audit(paths, scale, root) for k, paths in files.items()},
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
