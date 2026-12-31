"""Credit assignment on immutable, complete PushT batches. All clocks count decisions, not frames."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reward import Scale, geometry, score

NAMES = ("D-1000", "Drep-1000", "D-2000", "Drep-2000")
LAM = (95, 80, 50, 0)


def follow(x):
    return np.vstack((x[1:], np.zeros_like(x[:1])))


def advantage(td, active, lam):
    a = np.zeros_like(td)
    tail = 0.0
    for t in range(len(td) - 1, -1, -1):
        tail = (td[t] + lam * tail) * active[t]
        a[t] = tail
    return a


def norm(a, active):
    return (a - a[active].mean()) / max(a[active].std(), 1.0e-5) * active


def batch(z, spec, name, j):
    count = z["count"]
    active = count > 0
    phi = z["baseline"]
    binary = z["binary"]
    hit = z["hit"]
    p = z["pre_update"].astype(float) * active
    reward = z["reward"]
    assert int(z["interval"]) == 8 and active.shape[1] == 32 and active[0].all()
    assert np.all(active[:-1] >= active[1:])
    assert not (binary.astype(bool) & follow(active)).any()
    np.testing.assert_array_equal(binary.sum(0), hit)
    np.testing.assert_array_equal(count.sum(0), z["lengths"])
    shaped = score(z, Scale(**spec["scale"]))
    for k in ("reward", "count", "binary", "baseline"):
        np.testing.assert_allclose(shaped[k], z[k], rtol=0, atol=2e-12)
    np.testing.assert_allclose(reward.sum(0) + phi[0], hit, atol=2e-12, rtol=0)
    td = binary + follow(p) - p
    np.testing.assert_allclose(td, reward + follow(p - phi) - (p - phi), atol=2e-12, rtol=0)
    t, i = np.where(active)
    base = np.r_[0, np.cumsum(z["lengths"] + 1)[:-1]]
    start = base[i] + t * 8
    end = start + count[t, i]
    before = z["state"][start]
    after = z["state"][end]
    gap, dist, angle = geometry(before)
    _, dist1, angle1 = geometry(after)
    dc = after[:, 8] - before[:, 8]
    left = active.sum(0)[i] - 1 - t
    # No movement of the T through ALL 24 recorded physical actions. Never extrapolate past stop.
    obs = z["lengths"][i] - t * 8 >= 24
    still = obs.copy()
    for shift in range(1, 25):
        still[obs] &= (
            np.max(np.abs(z["state"][start[obs] + shift, :3] - before[obs, :3]), axis=1) <= 1e-8
        )
    future = np.minimum(start + 24, base[i] + z["lengths"][i])
    best = np.maximum.reduce([z["state"][np.minimum(end + k, future), 8] for k in range(17)])
    rec = {
        "name": name,
        "step": j,
        "t": t,
        "i": i,
        "origin": z["seeds"][i],
        "frames_left": 300 - 8 * t,
        "y": hit[i],
        "k": left,
        "c": before[:, 8],
        "dc": dc,
        "gap": gap,
        "dist": dist,
        "angle": angle,
        "worse": (dc < -1e-8) & (dist1 >= dist) & (angle1 >= angle),
        "obs": obs,
        "still": still,
        "recover": best > before[:, 8] + 0.001,
        "phi": phi[active],
        "p": p[active],
        "p_last": p[active.sum(0)[i] - 1, i],
        "td": td[active],
        "reward": reward[active],
    }
    for l in LAM:
        a = advantage(td, active, l / 100)
        az = norm(a, active)
        if l == 95:
            np.testing.assert_allclose(
                z["value_target"][active], (p - phi + a)[active], atol=6e-6, rtol=0
            )
            np.testing.assert_allclose(z["advantage"][active], az[active], atol=1e-5, rtol=0)
        rec[f"raw{l}"] = a[active]
        rec[f"a{l}"] = az[active]
    return pd.DataFrame(rec)


def load(root, n):
    frames = []
    for name in NAMES:
        folder = root / "live" / name
        rows = json.loads((folder / "curve.json").read_text())
        spec = json.loads((folder / "spec.json").read_text())
        assert (spec["method"], spec["seed"]) == (name.split("-")[0], int(name.split("-")[1]))
        for j in range(1, n + 1):
            with np.load(root / "events" / f"{name}_{j:02}.npz") as archive:
                z = dict(archive)
            assert (
                rows[j - 1]["step"] == j
                and str(z["trajectory_sha"]) == rows[j - 1]["trajectory_sha"]
            )
            assert str(z["commands"]) == rows[j - 1]["commands"]
            frames.append(batch(z, spec, name, j))
    x = pd.concat(frames, ignore_index=True)
    assert (x.t == 0).sum() == 4 * n * 32
    assert (x[x.t == 0].groupby("origin").size() == 8).all()
    assert not set(x.loc[x.step <= 24, "origin"]) & set(x.loc[x.step > 24, "origin"])
    return x


def groups(x):
    near = (x.c >= 0.90) & (x.k > 0)
    return {
        "all": x.k > 0,
        "near": near,
        "flat": near & (x.dc.abs() < 1e-10),
        "stall": near & x.still,
        "retreat": near & (x.dc < -0.001),
        "worse": near & x.worse,
        "gain": near & (x.dc > 0.001),
        "unrecovered": near & (x.dc < -0.001) & (~x.recover) & x.obs,
    }


def summarize(x):
    rows = []
    for name, mask in groups(x).items():
        for part in ("all", "win", "fail"):
            q = x.loc[mask & ({"all": True, "win": x.y, "fail": ~x.y}[part])]
            if not len(q):
                continue
            term = q.y.astype(float) - q.p_last
            v = {
                "event": name,
                "part": part,
                "n": len(q),
                "tdpos": int((q.td > 0).sum()),
                "rpos": int((q.reward > 1e-9).sum()),
                "rawpos": int((q.raw95 > 0).sum()),
                "future": int(((q.raw95 > 0) & (q.td <= 0)).sum()),
                "center": int(((q.raw95 <= 0) & (q.a95 > 0)).sum()),
                "centerneg": int(((q.raw95 > 0) & (q.a95 <= 0)).sum()),
                "r": q.reward.mean(),
                "td": q.td.mean(),
                "recover": q.recover.mean(),
            }
            for l in LAM:
                a = q[f"a{l}"]
                r = q[f"raw{l}"]
                t = (l / 100) ** q.k * term
                v.update(
                    {
                        f"pos{l}": int((a > 0).sum()),
                        f"mean{l}": a.mean(),
                        f"flip{l}": int(((r > 0) != (r - t > 0)).sum()),
                        f"raw{l}": r.mean(),
                        f"end{l}": t.mean(),
                        f"rest{l}": (r - t).mean(),
                    }
                )
            rows.append(v)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    x = load(root, 56)
    x.to_parquet(root / "report" / "x.parquet")
    print("decisions", len(x), "wins", x.y[x.t == 0].sum())
    s = summarize(x)
    s.to_csv(root / "report" / "breakdown.csv", index=False)
    print(
        s[
            [
                "event",
                "part",
                "n",
                "rpos",
                "tdpos",
                "rawpos",
                "future",
                "center",
                "centerneg",
                "pos95",
                "pos80",
                "pos50",
                "pos0",
                "flip95",
                "r",
                "td",
                "raw95",
                "end95",
                "mean95",
                "mean80",
                "mean50",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
