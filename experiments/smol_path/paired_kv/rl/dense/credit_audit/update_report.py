"""Aggregate one-update replays. Deliberately keep tensors and action arrays private."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def cos(a, b):
    x, y = a.astype(float).ravel(), b.astype(float).ravel()
    return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


def run(root, names):
    rows = []
    responses = []
    decisions = pd.read_parquet(root / "report" / "test.parquet")
    for name in names:
        z = dict(np.load(root / "eval" / f"{name}.npz"))
        e = dict(np.load(root / "events" / f"{name}_49.npz"))
        keep = e["count"] > 0
        assert keep.sum() == len(z["adv_error"])
        d = decisions[(decisions.name == name) & (decisions.step == 49)].copy()
        np.testing.assert_array_equal(np.stack(np.where(keep), 1), d[["t", "i"]])
        for l in (95, 80, 50):
            a = z[f"adv_{l}"][keep]
            assert np.isfinite(a).all() and abs(a.mean()) < 1e-5
            row = {
                "name": name,
                "lam": l,
                "n": len(a),
                "adv_cos": cos(a, z["adv_95"][keep]),
                "action_cos": cos(z["move_95"], z[f"move_{l}"]),
            }
            for k in (
                "gradient_cos",
                "step_cos",
                "step_norm",
                "descent_cos",
                "px_rms",
                "grad_norm",
                "clip2",
            ):
                row[k] = float(z[f"{k}_{l}"])
            for k in ("mu", "p", "adv"):
                diff = z[f"{k}_error"]
                row[f"{k}_rms"] = np.sqrt(np.mean(diff**2))
                row[f"{k}_max"] = float(abs(diff).max())
            for k in ("score", "unseen", "distance"):
                delta = z[f"{k}_{l}"][keep]
                row[f"{k}_alignment"] = float(np.mean(a * delta))
                row[f"{k}_correlation"] = np.corrcoef(a, delta)[0, 1]
                row[f"{k}_agreement"] = float((a * delta > 0).mean())
            rows.append(row)
            for hit in (True, False):
                m = ((d.c >= 0.90) & (d.k > 0) & (d.y == hit)).to_numpy()
                responses.append(
                    {
                        "name": name,
                        "lam": l,
                        "win": hit,
                        "n": int(m.sum()),
                        "positive": int((a[m] > 0).sum()),
                        "score_up": int((z[f"unseen_{l}"][keep][m] > 0).sum()),
                    }
                )

    d = pd.DataFrame(rows)
    print(
        d[
            [
                "name",
                "lam",
                "adv_cos",
                "gradient_cos",
                "step_cos",
                "action_cos",
                "px_rms",
                "descent_cos",
                "score_correlation",
                "unseen_correlation",
                "distance_correlation",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(d.drop(columns="name").groupby("lam").mean().T.round(5).to_string())
    if len(names) == 4:
        assert len(set(names)) == 4 and int(d.n.sum()) == 4175 * 3
        d.to_csv(root / "report" / "updates.csv", index=False)
        counts = pd.DataFrame(responses)
        counts.to_csv(root / "report" / "response.csv", index=False)
        print(counts.groupby(["lam", "win"])[["n", "positive", "score_up"]].sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or ["D-1000", "Drep-1000", "D-2000", "Drep-2000"])
