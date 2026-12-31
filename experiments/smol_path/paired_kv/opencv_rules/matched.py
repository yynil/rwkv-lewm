"""Compare RGB rollouts with the private 40k SFT reports by shared starts."""

import json
from pathlib import Path
import sys
import numpy as np


def extract(folder):
    from reset_keys import keys

    data = {}
    resets = keys()
    for tag, panel in [("eval", "fixed"), ("new", "reserved")]:
        rows = json.loads((folder / f"{panel}.json").read_bytes())["rows"]
        data[tag] = dict(
            starts=resets[tag],
            rows=[
                {k: r[k] for k in ("seed", "success", "steps", "coverage", "reach90", "slip")}
                for r in rows
            ],
        )
    return data


def compare(data, root):
    results = {}
    for tag, base in [("eval", 1000), ("new", 73000)]:
        keys = data[tag]["starts"]
        assert len(keys) == 10
        rows = data[tag]["rows"]
        refs = []
        for seed in [1000, 2000]:
            report = json.loads((root / f"SFT-{seed}" / f"{tag}-40000.json").read_bytes())
            assert report["step"] == 40000 and not report["adaptive"]
            assert [b["start_sha"] for b in report["blocks"]] == keys
            refs.append(report["rows"])
        assert all(
            [r["seed"] for r in side] == list(range(base, base + 100)) for side in [rows, *refs]
        )
        a = np.array([r["success"] for r in rows], bool)
        b = np.array([[r["success"] for r in side] for side in refs], bool)
        pairs = 100 * (a.astype(float) - b.mean(axis=0))
        sample = np.random.default_rng(20260421).choice(pairs, (20000, 100)).mean(axis=1)

        def summary(side):
            return dict(
                n=len(side),
                wins=sum(r["success"] for r in side),
                reach90=sum(r["reach90"] for r in side),
                slips=sum(r["slip"] for r in side),
                mean_steps=float(np.mean([r["steps"] for r in side])),
                peak=float(np.mean([r["coverage"] for r in side])),
            )

        results[tag] = dict(
            reset_blocks=20,
            expert=summary(rows),
            sft=summary(refs[0] + refs[1]),
            sft_wins=b.sum(axis=1).tolist(),
            difference_pp=float(pairs.mean()),
            bootstrap95_pp=np.percentile(sample, [2.5, 97.5]).tolist(),
            gained=(a & ~b).sum(axis=1).tolist(),
            lost=(~a & b).sum(axis=1).tolist(),
        )
    return results


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        out = extract(Path(sys.argv[2]))
    elif sys.argv[1] == "compare":
        out = compare(json.load(sys.stdin), Path(sys.argv[2]))
    else:
        raise SystemExit("Use extract RESULTS_DIR or compare G95_DIR")
    print(json.dumps(out))
