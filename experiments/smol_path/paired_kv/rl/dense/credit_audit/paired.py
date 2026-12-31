"""Decompose closed-loop changes on exactly matched starts. No exploratory batches."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read(p, j):
    obj = json.loads(p.read_text())
    assert obj["step"] == j
    a = pd.DataFrame(obj["rows"]).set_index("seed")
    assert len(a) == 100 and a.index.is_unique
    assert ((a.coverage > 0.95) == a.success).all()
    return a


def paired(root, fresh):
    rows = []
    intervals = []
    rng = np.random.default_rng(41)
    resample = rng.integers(100, size=(20000, 100))
    for method in ("D", "Drep"):
        for j in (24, 48):
            for ref in ("SFT", "terminal"):
                hits = []
                totals = []
                ids = []
                for seed in (1000, 2000):
                    name = f"{method}-{seed}"
                    a = read(root / "live" / name / f"eval-{j:05d}.json", j)
                    b = (
                        read(fresh / "study2" / f"Hybrid-{seed}" / "eval-40000.json", 40000)
                        if ref == "SFT"
                        else read(fresh / "rl2" / name / f"eval-{j:05d}.json", j)
                    )
                    assert a.index.equals(b.index)
                    common = (a.coverage >= 0.90) & (b.coverage >= 0.90)
                    lost = b.success & ~a.success
                    new = a.success & ~b.success
                    paired_diff = a.success.astype(int) - b.success.astype(int)
                    hits.append((paired_diff * common).to_numpy())
                    totals.append(common.to_numpy())
                    ids.append(a.index)
                    assert paired_diff.sum() == new.sum() - lost.sum()
                    rows.append(
                        {
                            "method": method,
                            "step": j,
                            "ref": ref,
                            "seed": seed,
                            "wins": a.success.sum(),
                            "ref_wins": b.success.sum(),
                            "reached": (a.coverage >= 0.9).sum(),
                            "ref_reached": (b.coverage >= 0.9).sum(),
                            "common": common.sum(),
                            "wins_common": a.success[common].sum(),
                            "ref_common": b.success[common].sum(),
                            "lost_near": (lost & common).sum(),
                            "lost_far": (lost & ~common).sum(),
                            "new_near": (new & common).sum(),
                            "new_far": (new & ~common).sum(),
                        }
                    )
                assert ids[0].equals(ids[1])
                diff, den = np.sum(hits, axis=0), np.sum(totals, axis=0)
                samples = diff[resample].sum(1) / den[resample].sum(1)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                intervals.append(
                    {
                        "method": method,
                        "step": j,
                        "ref": ref,
                        "n": den.sum(),
                        "pp": 100 * diff.sum() / den.sum(),
                        "low": 100 * lo,
                        "high": 100 * hi,
                    }
                )
    ci = pd.DataFrame(intervals)
    print(ci.round(2).to_string(index=False))
    ci.to_csv(root / "report" / "common.csv", index=False)
    f = pd.DataFrame(rows)
    f.to_csv(root / "report" / "closed.csv", index=False)
    print(
        f.groupby(["method", "step", "ref"]).sum(numeric_only=True).drop(columns="seed").to_string()
    )


if __name__ == "__main__":
    paired(Path(sys.argv[1]), Path(sys.argv[2]))
