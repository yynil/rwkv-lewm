"""Count delays once per episode and measure what happens after the block moves again."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from near_goal import batches, unpack


def delays(fresh, work, episodes):
    rows = []
    eid = -1
    for g, arm, rnd, p, _, _ in batches(fresh, work / "live"):
        with np.load(p) as a:
            traces = unpack({k: a[k] for k in ("lengths", "state")})
        for states in traces:
            eid += 1
            rec = episodes.loc[eid]
            assert (rec.group, str(rec.arm), rec.rnd, rec.n) == (g, str(arm), rnd, len(states) - 1)
            if not rec.anydec:
                continue
            x = int(rec.firstdec)
            if 300 - x < 24:
                continue
            assert states[x, 8] >= 0.9 and x % 8 == 0
            motion = np.flatnonzero(np.max(abs(states[x + 1 :, :3] - states[x, :3]), axis=1) > 1e-7)
            dt = int(motion[0] + 1) if len(motion) else None
            assert dt is not None or not rec.win
            change = states[min(len(states) - 1, x + dt + 3), 8] - states[x, 8] if dt else np.nan
            rows.append(
                {
                    "episode": eid,
                    "group": g,
                    "arm": arm,
                    "win": rec.win,
                    "t": x,
                    "delay": dt,
                    "phase": "1-8" if dt and dt <= 8 else ("9-24" if dt and dt <= 24 else "over24"),
                    "push4": change,
                    "better": change > 0.001,
                    "worse": change < -0.001,
                }
            )
    assert eid + 1 == len(episodes)
    return pd.DataFrame(rows)


def report(fresh, work):
    ep = pd.read_csv(work / "episodes.csv").set_index("episode")
    win = pd.read_csv(work / "intervals.csv")
    contacts = pd.read_csv(work / "raw_contact.csv")
    full = win[~win.terminal].merge(
        contacts, on=["episode", "t"], validate="1:1", suffixes=("", "_replay")
    )
    assert len(full) == len(contacts) == (~win.terminal).sum()
    assert (full.flat == full.flat_replay).all()
    np.testing.assert_allclose(full.path, full.path_replay, rtol=0, atol=5.1e-6)
    z = full[full.flat].copy()
    assert z.static.all() and (z.reward == 0).all()
    z["positive"] = z.adv > 0
    print(
        z.groupby(["group", "win"]).agg(
            {"touch": ["sum", "size"], "path": "median", "positive": "sum", "adv": "mean"}
        )
    )
    r = ep[ep.reach]
    print(
        r.groupby(["group", "win"]).agg(
            {"flats": [lambda x: (x > 0).sum(), "size"], "longest": lambda x: (x >= 3).sum()}
        )
    )
    print(r[r.longest >= 3].groupby("group").flats.agg(["size", "sum"]))
    d = delays(fresh, work, ep)
    d.to_csv(work / "delays.csv", index=False)
    print(d.groupby(["group", "phase"]).win.agg(["sum", "size", "mean"]))
    print(
        d[d.phase != "over24"]
        .groupby(["group", "win"])
        .agg({"better": "sum", "worse": "sum", "t": "size"})
    )


if __name__ == "__main__":
    report(Path(os.environ["F"]), Path(os.environ["W"]))
