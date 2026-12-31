"""Regression tests on synthetic episodes and the complete post-fit split."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from calibration import auc
from time_credit import estimate


def small():
    count = torch.tensor([[8, 1], [2, 0]])
    hit = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    phi = torch.tensor([[0.1, 0.3], [0.2, 0.0]])
    p = torch.tensor([[0.3, 0.6], [0.5, 0.0]], requires_grad=True)
    c = torch.tensor([[0.25, 0.94], [0.93, 0.0]])
    out = estimate(count, hit, phi, p, c, base=1)
    torch.testing.assert_close(out.raw, torch.tensor([[0.7, 0.4], [0.5, 0.0]]))
    torch.testing.assert_close(out.dense_target, torch.tensor([[0.9, 0.7], [0.8, 0.0]]))
    assert not out.raw.requires_grad
    out = estimate(count, hit, phi, p, c, base=0.95, near=0.5)
    torch.testing.assert_close(out.terminal_weight, torch.tensor([[0.95, 1.0], [1.0, 0.0]]))
    torch.testing.assert_close(out.raw[0, 0], torch.tensor(0.675))
    p2 = p.detach().clone()
    p2[-1, 1] = 277
    torch.testing.assert_close(
        out.normalized, estimate(count, hit, phi, p2, c, base=0.95, near=0.5).normalized
    )
    for a, b in [(count, hit.flip(0)), (count, hit * 0), (count.flip(0), hit), (count, hit * 2)]:
        try:
            estimate(a, b, phi, p, c)
        except ValueError:
            continue
        raise RuntimeError("Invalid batch accepted")
    h = torch.zeros(38, 1)
    p = torch.ones_like(h) * 0.4
    count = torch.full_like(h, 8, dtype=torch.int64)
    count[-1] = 4
    r = estimate(count, h, h, p, h, base=0.5)
    torch.testing.assert_close(r.raw[-1], torch.tensor([-0.4]))
    torch.testing.assert_close(r.raw[-2], torch.tensor([-0.2]))
    torch.testing.assert_close(r.raw, -0.4 * r.terminal_weight)


def run(root):
    small()
    out = root / "report"
    x = pd.read_parquet(out / "test.parquet")
    forks = pd.read_parquet(out / "fork.parquet")
    coeff = json.loads((out / "fits.json").read_text())["both"]
    modes = [(m, k) for m in ("original", "clock") for k in ("95", "80", "50", "local")]
    all_rows = []
    for (name, j), d in x.groupby(["name", "step"]):
        z = dict(np.load(root / "events" / f"{name}_{j:02}.npz"))
        active = z["count"] > 0
        np.testing.assert_array_equal(np.stack(np.where(active), 1), d[["t", "i"]])
        c = np.zeros_like(z["baseline"])
        c[active] = d.c
        arrays = [
            torch.from_numpy(v)
            for v in (z["count"], z["binary"], z["baseline"], z["pre_update"].astype(float), c)
        ]
        row = d[["name", "step", "t", "i", "k", "c", "y", "worse", "still"]].copy()
        for m, k in modes:
            kwargs = {"base": 0.95, "near": 0.50} if k == "local" else {"base": int(k) / 100.0}
            r = estimate(*arrays, **kwargs, coeff=coeff if m == "clock" else None)
            code = f"{m}{k}"
            row[code] = r.normalized.numpy()[active]
            if k != "local":
                np.testing.assert_allclose(
                    r.terminal_weight.numpy()[active], (int(k) / 100.0) ** d.k, atol=1e-10
                )
                if m == "original":
                    np.testing.assert_allclose(row[code], d[f"a{k}"], atol=1e-9)
            if m == "clock":
                np.testing.assert_allclose(r.predicted.numpy()[active], d.both, atol=1e-9)
            if code == "original95":
                np.testing.assert_allclose(row[code], z["advantage"][active], atol=1e-5)
                np.testing.assert_allclose(
                    r.dense_target.numpy()[active], z["value_target"][active], atol=1e-5
                )
        all_rows.append(row)
    test = pd.concat(all_rows, ignore_index=True)
    keys = ["name", "step", "t", "i"]
    pair = test[test.c >= 0.90].merge(
        forks[keys + ["sampled", "mean_hit", "actual", "base"]], on=keys, validate="one_to_one"
    )
    assert len(pair) == 9444 and len(test) == 135787
    selected = pair[pair.sampled != pair.mean_hit]
    proxy = pair[~pair.sampled & ~pair.mean_hit & ((pair.actual - pair.base).abs() > 0.01)]
    assert len(selected) == 332 and len(proxy) == 1288
    rows = []
    for m, k in modes:
        key = m + k
        weight = test[key] ** 2
        rows.append(
            {
                "model": m,
                "lam": k,
                "terminal": weight[test.k == 0].sum() / weight.sum(),
                "last3": weight[test.k < 3].sum() / weight.sum(),
                "match": ((pair[key] > 0) == pair.y).mean(),
                "hit8": ((selected[key] > 0) == selected.sampled).mean(),
                "auc8": auc(selected.sampled.to_numpy(), selected[key]),
                "auc_proxy": auc((proxy.actual > proxy.base).to_numpy(), proxy[key]),
                "good_in_failure": (
                    (proxy.actual > proxy.base) & (~proxy.y) & (proxy[key] > 0)
                ).sum(),
                "stall_win": (pair.loc[pair.still & pair.y, key] > 0).sum(),
                "worse_win": (pair.loc[pair.worse & pair.y, key] > 0).sum(),
                "rescue": (selected.loc[~selected.sampled & selected.y, key] > 0).sum(),
            }
        )
    stats = pd.DataFrame(rows)
    print(stats.round(4).to_string(index=False))
    stats.to_csv(out / "schedule.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--synthetic-only"]:
        small()
        print("Synthetic GAE tests passed")
    else:
        run(Path(sys.argv[1]))
