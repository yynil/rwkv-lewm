"""Quantify local action differences without assuming a coverage retreat is a policy error."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from calibration import auc, credit_replay


def read(root):
    ref = pd.read_parquet(root / "report/test.parquet")
    idx = ["name", "step", "t", "i"]
    keys = []
    for f in sorted((root / "branches").glob("*.json")):
        name, j = f.stem.split("_")
        x = pd.DataFrame(json.loads(f.read_text()))
        x["step"] = int(j)
        x["name"] = name
        keys.append(x)
    pairs = pd.concat(keys, ignore_index=True)
    for m in ("both", "prior_clock"):
        v = credit_replay(ref, m)
        for l in (95, 80, 50, 0):
            ref[f"{m}{l}"] = v[f"a{l}"]
    near = ref.loc[ref.c >= 0.90]
    d = pd.merge(near, pairs, on=idx, how="inner", validate="one_to_one")
    assert len(pairs) == len(d) == len(near) == 9444
    np.testing.assert_allclose(d.actual, d.c + d.dc, atol=1e-9, rtol=0)
    assert (d.sampled == (d.y & (d.k == 0))).all()
    return d


def report(root, d):
    out = root / "report"
    d.to_parquet(out / "fork.parquet")
    print(pd.crosstab([d.sampled, d.mean_hit], d.y))
    table = []
    dx = d.actual - d.base
    for key, mask, pos in [
        ("hit8", d.sampled != d.mean_hit, d.sampled),
        ("both_miss_1pp", (~d.sampled) & (~d.mean_hit) & (dx.abs() > 0.01), dx > 0),
        ("both_miss_2pp", (~d.sampled) & (~d.mean_hit) & (dx.abs() > 0.02), dx > 0),
        ("both_miss_5pp", (~d.sampled) & (~d.mean_hit) & (dx.abs() > 0.05), dx > 0),
        ("worse_in_win", d.worse & d.y & (~d.sampled) & (~d.mean_hit) & (dx.abs() > 0.01), dx > 0),
        ("better_in_failure", (~d.y) & (~d.mean_hit) & (dx > 0.01), dx > 0),
    ]:
        for m in ("a", "both", "prior_clock"):
            for l in (95, 80, 50, 0):
                v = d.loc[mask, f"{m}{l}"].to_numpy()
                positive = pos[mask].to_numpy()
                tp = int((v[positive] > 0).sum())
                tn = int((v[~positive] < 0).sum())
                count = int(positive.sum())
                neg = len(v) - count
                table.append(
                    {
                        "group": key,
                        "model": m,
                        "lam": l,
                        "n": len(v),
                        "positive": count,
                        "tp": tp,
                        "neg": neg,
                        "tn": tn,
                        "accuracy": (tp + tn) / len(v),
                        "balanced": (tp / count + tn / neg) / 2 if count and neg else np.nan,
                        "auc": auc(positive, v),
                    }
                )
    frame = pd.DataFrame(table)
    frame.to_csv(out / "fork.csv", index=False)
    print(
        frame.loc[
            (frame.model != "prior_clock")
            & frame.group.isin(["hit8", "both_miss_1pp", "worse_in_win", "better_in_failure"])
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        "slower wins",
        d.loc[d.mean_hit & (~d.sampled) & d.y, ["a95", "a80", "a50", "both95", "both80", "both50"]]
        .gt(0)
        .sum(),
    )
    for name, grp in d.groupby("name"):
        print(
            name,
            len(grp),
            int(grp.sampled.sum()),
            int(grp.mean_hit.sum()),
            int((grp.mean_hit & ~grp.sampled).sum()),
            int((~grp.mean_hit & grp.sampled).sum()),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report(root, read(root))
