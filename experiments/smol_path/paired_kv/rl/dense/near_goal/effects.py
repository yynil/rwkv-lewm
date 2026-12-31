"""Recompute conditional outcomes, paired effects and scene-cluster uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd


def data(work):
    rows = []
    for folder in ("branch", "r24", "extended"):
        for file in sorted((work / folder).glob("*.npz")):
            with np.load(file) as z:
                labels = ("8", "4", "2", "8+jitter") if len(z["hit"]) == 4 else ("8", "4")
                mode = folder if folder != "branch" else str(z["mode"])
                policy = str(z["policy"])
                source = policy if folder != "branch" else str(z["name"])
                version = (
                    policy[:3]
                    if mode in ("r24", "extended")
                    else ("sft" if policy.isdigit() else "r12")
                )
                a = z["active"]
                c = z["cover"]
                hit = z["hit"]
                t = z["time"]
                init = z["start"]
                assert np.isfinite(c).all() and np.isfinite(z["act"]).all()
                assert ((0 <= c) & (c <= 1)).all() and ((0 <= init) & (init < 0.950000000001)).all()
                if mode != "mid":
                    assert (init >= 0.9).all()
                np.testing.assert_array_equal(init, np.broadcast_to(init[0], init.shape))
                assert np.array_equal(hit, ((c > 0.95) & a).any(-1))
                assert (a == (np.arange(a.shape[-1]) < a.sum(-1)[..., None])).all()
                assert not ((c[:, :, :-1] > 0.95) & a[:, :, 1:]).any()
                assert (
                    (
                        a.sum(-1)
                        == np.minimum(
                            300 - t, {"r24": 8, "extended": 32, "first": 32, "mid": 12}[mode]
                        )
                    )
                    | hit
                ).all()
                if mode != "mid":
                    k = 3 if mode == "first" else 2
                    for j in range(1, k):
                        count = int(labels[j])
                        np.testing.assert_array_equal(
                            z["act"][0, :, :count], z["act"][j, :, :count]
                        )
                        np.testing.assert_allclose(
                            c[0, :, :count], c[j, :, :count], rtol=0, atol=1e-9
                        )
                for i, (eid, scene, start) in enumerate(
                    zip(z["ids"], z["scene"], z["time"], strict=True)
                ):
                    for k, label in enumerate(labels):
                        y = c[k, i, a[k, i]]
                        rows.append(
                            {
                                "mode": mode,
                                "version": version,
                                "policy": policy,
                                "source": source,
                                "origin": "sft"
                                if source.isdigit() or mode in ("r24", "extended")
                                else "rl",
                                "arm": "Drep" if "Drep" in policy else "D",
                                "episode": eid,
                                "scene": scene,
                                "t": start,
                                "seed": int(policy[-4:]),
                                "cycle": label,
                                "n": len(y),
                                "start": init[k, i],
                                "hit": int(hit[k, i]),
                                "peak": max(y.max(), init[k, i]),
                                "end": y[-1],
                                "lost": int(y.min() < 0.9),
                                "finish_below": int(y[-1] < 0.9),
                                "fall4": int(y[:4].min() < 0.9),
                                "flat": int(np.max(abs(y - init[k, i])) < 1e-10),
                                "first8": int(y[:8].max() > 0.95),
                                "flat8": int(
                                    len(y) >= 8 and np.max(abs(y[:8] - init[k, i])) < 1e-10
                                ),
                                "first4": int(y[:4].max() > 0.95),
                                "end4": y[min(3, len(y) - 1)],
                            }
                        )
    return pd.DataFrame(rows)


def paired(a, b, attr="hit"):
    # a minus b, retaining all repeated draws and both seeds for a given scene together.
    keys = ["scene", "episode"] + (["arm"] if a["mode"].iat[0] in ("r24", "extended") else [])
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    x = a.set_index(keys).sort_index()
    y = b.set_index(keys).sort_index()
    assert x.index.equals(y.index)
    np.testing.assert_allclose(x.start, y.start, atol=1e-9, rtol=0)
    assert (x.t == y.t).all()
    diff = (x[attr] - y[attr]) * 100
    s = diff.groupby(level="scene").agg(["sum", "size"])
    rng = np.random.default_rng(49109)
    avg = []
    for _ in range(20):
        ids = rng.integers(0, len(s), (1000, len(s)))
        avg.extend(s["sum"].to_numpy()[ids].sum(1) / s["size"].to_numpy()[ids].sum(1))
    lo, hi = np.quantile(avg, [0.025, 0.975])
    return (
        int((diff > 0).sum()),
        int((diff < 0).sum()),
        round(diff.mean(), 2),
        round(lo, 2),
        round(hi, 2),
        len(s),
    )


def compare(z):
    if not len(z):
        return
    k = z[z.cycle == "8"]
    print(z["mode"].iat[0], z.version.iat[0], z.origin.iat[0], len(k), z.scene.nunique())
    for label in ("8", "4", "2", "8+jitter"):
        x = z[z.cycle == label]
        if not len(x):
            continue
        print(
            label,
            x[["hit", "lost", "finish_below", "flat8", "first4", "first8", "fall4"]]
            .sum()
            .to_list(),
            round(x.peak.mean() * 100, 2),
            round(x.end.mean() * 100, 2),
            paired(x, k) if label != "8" else "",
        )
    print("stratified hits", z.groupby(["seed", "cycle"]).hit.sum().to_dict())


def verify_contacts(d, root):
    for mode, total in (("first", 716), ("mid", 208), ("r24", 1432), ("extended", 1432)):
        rows = d[(d["mode"] == mode) & (d.origin == "sft")]
        keys = ["episode", "t", "cycle"]
        if mode in ("r24", "extended"):
            keys.append("policy")
        logs = pd.read_csv(root / f"{mode}_contact.csv", dtype={"cycle": str})
        y = rows.merge(logs, on=keys, validate="1:1", suffixes=("", "_replay"))
        assert len(y) == len(rows) == len(logs) == total
        assert (y.hit == y.hit_replay).all() and (y.stationary == y.flat).all()
        y["touch"] = (y.contact_step > 0).astype(int)
        if mode == "mid":
            y = y[y.start >= 0.90]
            assert len(y) == 174
        print(mode)
        print(
            y.groupby(["version", "cycle"])
            .agg(
                {
                    "hit": ["sum", "size"],
                    "lost": "sum",
                    "touch": "sum",
                    "flat": "sum",
                    "flat8": "sum",
                    "fall4": "sum",
                    "end": "mean",
                }
            )
            .to_string()
        )
        if mode == "extended":
            print(
                y.groupby(["policy", "cycle"])[["hit", "lost", "touch", "flat"]].sum().to_string()
            )
        for version, x in y.groupby("version"):
            for k in ("hit", "lost", "touch", "flat", "fall4"):
                print(mode, version, "4 vs 8", k, paired(x[x.cycle == "4"], x[x.cycle == "8"], k))


def summaries(d):
    for _, z in d.groupby(["mode", "version", "origin"]):
        compare(z)
    for mode in ("r24", "extended"):
        t = d[d["mode"] == mode]
        if t.version.nunique() == 2 and (t.version == "rl2").sum() == (t.version == "rl3").sum():
            for k, v in t.groupby("cycle"):
                for attr in ("hit", "flat", "lost", "end"):
                    print(mode, k, attr, paired(v[v.version == "rl3"], v[v.version == "rl2"], attr))
    a = d[(d["mode"] == "first") & (d.origin == "rl")]
    if a.version.nunique() == 2 and (a.version == "sft").sum() == (a.version == "r12").sum():
        for k, v in a.groupby("cycle"):
            print("r12 vs sft", k, paired(v[v.version == "r12"], v[v.version == "sft"]))


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    table = data(root)
    table.to_csv(root / "effects.csv", index=False)
    verify_contacts(table, root)
    summaries(table)
