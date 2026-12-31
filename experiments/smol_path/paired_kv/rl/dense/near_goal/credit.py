"""Offline sensitivity only. Hold rollouts and pre-update residual values fixed."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from near_goal import batches


def gae(r, v, active, lam):
    out = np.zeros_like(r)
    tail = nxt = np.zeros_like(v[0])
    for i in reversed(range(len(r))):
        tail = (r[i] + nxt - v[i] + lam * tail) * active[i]
        out[i] = tail
        nxt = v[i] * active[i]
    x = out[active]
    return (out - x.mean()) / max(1e-5, x.std()) * active


def report(fresh, work):
    a = pd.read_csv(work / "intervals.csv")
    sel = a[(a.group == "RL") & ~a.terminal].copy()
    sel["kind"] = np.select(
        [sel.flat, sel.end - sel.c > 0.001, sel.end - sel.c < -0.001],
        ["flat", "gain", "retreat"],
        default="small",
    )
    labels = [
        ("original", 0.95),
        ("lambda90", 0.9),
        ("lambda80", 0.8),
        ("lambda50", 0.5),
        ("one_step", 0.0),
    ]
    err = []
    for g, arm, rnd, _, p, _ in batches(fresh, work / "live"):
        if g != "RL":
            continue
        rows = (sel.arm == arm) & (sel.rnd == rnd)
        ix = (sel.loc[rows, "t"].to_numpy() // 8, sel.loc[rows, "index"].to_numpy())
        with np.load(p) as a:
            active = a["count"] > 0
            v = a["pre_update"].astype(float) - a["baseline"]
            for key, lam in labels:
                adv = gae(a["reward"], v, active, lam)
                if key == "original":
                    err.append(abs(adv - a["advantage"]).max())
                    np.testing.assert_allclose(adv, a["advantage"], rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(
                        sel.loc[rows, "adv"], a["advantage"][ix], rtol=0, atol=1e-12
                    )
                sel.loc[rows, key] = adv[ix]
    assert len(err) == 54 and len(sel) == 3347 and (sel.adv > 0).equals(sel.original > 0)
    labels = [k for k, _ in labels]
    assert sel[labels].notna().all().all()
    print("max replay discrepancy", max(err))
    assert (sel.loc[sel.kind == "retreat", "reward"] < 0).all()
    print(sel.groupby(["win", "kind"])[["reward"] + labels].mean().to_string())
    pos = sel[labels].gt(0).astype(int)
    pos["count"] = 1
    print(pos.groupby([sel.win, sel.kind]).sum().to_string())
    sel.to_csv(work / "credit.csv", index=False)


if __name__ == "__main__":
    report(Path(os.environ["F"]), Path(os.environ["W"]))
