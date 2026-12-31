"""Out-of-time critic calibration and *offline* alternatives to the production baseline."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from credit import LAM, advantage, follow, norm, summarize
from scipy.optimize import minimize
from scipy.special import expit


def features(x, mode):
    # Only quantities that already exist at a live pre-decision. No episode lengths, outcome or future.
    phi = (x.phi.to_numpy() - 0.25) * 5
    stale = (x.p.to_numpy() - 0.35) * 5
    time = x.frames_left.to_numpy() / 300.0
    logt = np.log(time)
    ones = np.ones_like(phi)
    base = [ones, phi, phi**2, stale]
    if mode == "clock":
        return np.column_stack([ones, logt, time])
    if mode == "no_clock":
        return np.column_stack(base)
    if mode == "both":
        return np.column_stack([*base, logt, time, logt * phi, time * phi])
    if mode == "prior_clock":
        return np.column_stack([ones, phi, phi**2, logt, time, logt * phi, time * phi])
    raise KeyError(mode)


def calibrate(train, mode):
    feats = features(train, mode)
    y = train.y.to_numpy().astype(float)

    def fun(w):
        z = feats @ w
        loss = np.logaddexp(0, z).sum() - y @ z
        return loss + 0.5 * w[1:] @ w[1:], feats.T @ (expit(z) - y) + np.r_[0.0, w[1:]]

    fit = minimize(
        fun,
        np.zeros(feats.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "maxiter": 400},
    )
    assert fit.success
    return fit.x


def auc(y, p):
    n = y.sum()
    return (
        ((pd.Series(p).rank().to_numpy()[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
        if 0 < n < len(y)
        else float("nan")
    )


def credit_replay(x, model):
    # Replay *whole* 32-episode updates before any slice. Rebase V so V+Phi is the new P.
    out = x.copy().reset_index(drop=True)
    col = {f"{key}{l}": np.zeros(len(out)) for l in LAM for key in ("a", "raw")}
    col.update({k: np.zeros(len(out)) for k in ("p", "p_last", "td")})
    for _, batch in out.groupby(["name", "step"], sort=False):
        idx = batch.index.to_numpy()
        pair = batch.t.to_numpy(), batch.i.to_numpy()
        p, hit, mask = np.zeros((3, batch.t.max() + 1, 32))
        mask[pair] = 1
        active = mask.astype(bool)
        p[pair] = batch[model]
        hit[pair] = batch.y & (batch.k == 0)
        td = hit + follow(p) - p
        col["td"][idx] = td[pair]
        col["p"][idx] = p[pair]
        col["p_last"][idx] = p[active.sum(0)[pair[1]] - 1, pair[1]]
        for l in LAM:
            a = advantage(td, active, l / 100)
            col[f"raw{l}"][idx] = a[pair]
            col[f"a{l}"][idx] = norm(a, active)[pair]
    for k, v in col.items():
        out[k] = v
    return out


def brier_ci(test, pred, stat="p"):
    # Cluster resampling keeps four rollouts and D/Drep together within each initial scene.
    errors = (test[pred].clip(0, 1) - test.y) ** 2 - (test[stat].clip(0, 1) - test.y) ** 2
    blocks = errors.groupby(test.origin).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(496)
    vals = []
    for _ in range(40):
        parts = blocks[rng.integers(len(blocks), size=(100, len(blocks)))].sum(axis=1)
        vals.extend(parts[:, 0] / parts[:, 1])
    return np.quantile(vals, [0.025, 0.975])


def run(root):
    x = pd.read_parquet(root / "report/x.parquet")
    train = x[x.step <= 24].copy()
    test = x[x.step > 24].copy().reset_index(drop=True)
    assert not set(train.origin) & set(test.origin)
    assert len(test.loc[test.t == 0]) == 4096
    models = {"p": None}
    for mode in ("no_clock", "clock", "prior_clock", "both"):
        w = calibrate(train, mode)
        test[mode] = expit(features(test, mode) @ w)
        models[mode] = w.tolist()
    out = root / "report"
    (out / "fits.json").write_text(json.dumps(models))
    rows = []
    near = test.c >= 0.9
    for key, mask in dict(
        all=test.t >= 0,
        near=near,
        late=near & (test.frames_left <= 24),
        early=near & (test.frames_left > 160),
        once=near
        & (~test.loc[near].duplicated(["step", "name", "i"])).reindex(test.index, fill_value=False),
        **{s: near & (test.name == s) for s in test.name.unique()},
    ).items():
        d = test[mask]
        for m in models:
            pred = d[m].clip(0, 1)
            delta = brier_ci(d, m) if m in ("both", "prior_clock") else (np.nan, np.nan)
            rows.append(
                {
                    "stratum": key,
                    "model": m,
                    "n": len(d),
                    "obs": d.y.mean(),
                    "pred": pred.mean(),
                    "brier": ((pred - d.y) ** 2).mean(),
                    "auc": auc(d.y.to_numpy(), pred),
                    "low": delta[0],
                    "high": delta[1],
                }
            )
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(out / "calibration.csv", index=False)
    test["time_bin"] = pd.cut(test.frames_left, [0, 8, 24, 48, 96, 160, 240, 300])
    times = (
        test[near]
        .groupby("time_bin", observed=True)
        .agg(
            n=("y", "size"),
            hit=("y", "sum"),
            observed=("y", "mean"),
            original=("p", "mean"),
            calibrated=("both", "mean"),
            prior_clock=("prior_clock", "mean"),
        )
    )
    times.to_csv(out / "time.csv")
    print(times.round(4))
    for m in ("p", "both", "prior_clock"):
        replay = credit_replay(test, m)
        if m == "p":
            for k in ("p", "td", "raw95", "a95", "a50"):
                np.testing.assert_allclose(test[k], replay[k], atol=1e-9, rtol=0)
        s = summarize(replay)
        s.to_csv(out / f"{m}.csv", index=False)
        print(
            m,
            s[(s.event.isin(["worse", "stall", "gain"])) & (s.part != "all")][
                [
                    "event",
                    "part",
                    "n",
                    "tdpos",
                    "pos95",
                    "pos80",
                    "pos50",
                    "mean95",
                    "mean80",
                    "mean50",
                ]
            ]
            .round(3)
            .to_string(index=False),
        )
    test.drop(columns="time_bin").to_parquet(out / "test.parquet")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
