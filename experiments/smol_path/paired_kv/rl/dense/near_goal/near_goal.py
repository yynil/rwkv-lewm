"""PushT near-goal audit. Run with the dense reward module on the Python path."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from reward import Scale, geometry, score, unpack


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def batches(fresh, live):
    # 09:45:20 run snapshot, matching the original plateau alert.
    for name in ("D-1000", "Drep-1000", "D-2000", "Drep-2000"):
        nr = 13 if "1000" in name else 14
        spec = read(live / name / "spec.json")
        assert spec["interval"] == 8 and spec["reward"] == "sft_potential_v2"
        curves = read(live / name / "curve.json")
        assert len(curves) >= nr
        for i, row in enumerate(curves[:nr], 1):
            p = live / "training" / name / f"round-{i:05d}.npz"
            c = p.with_suffix(".credit.npz")
            assert (
                row["step"] == i
                and digest(p) == row["trajectory_sha"]
                and digest(c) == row["credit_sha"]
            )
            yield "RL", name, i, p, c, row
    root = fresh / "reward_v1"
    for line in (root / "archive.sha256").read_text().splitlines():
        h, f = line.split()
        assert digest(root / f) == h
    for name in ("raw", "recovered"):
        for p in sorted((root / name).rglob("*.npz")):
            c = root / "scored" / p.relative_to(root)
            if name == "raw":
                yield "SFT", p.parent.name, int(p.stem), p, c, None
            else:
                yield "old", p.parent.name, int(p.stem.split("-")[1]), p, c, None


def analyze(fresh, live):
    import pandas as pd

    scale = Scale(**read(fresh / "reward_v1/all.json")["scale"])
    epi, windows = [], []
    for group, arm, rnd, p, c, row in batches(fresh, live):
        with np.load(p) as b, np.load(c) as a:
            trace = {k: b[k] for k in ("state", "lengths", "hit")}
            assert int(b["interval"]) == 8
            if group == "SFT":
                assert (
                    str(b["parent_sha"])
                    == read(fresh / "study2" / f"Hybrid-{arm}" / "complete.json")["sha"]
                )
            acts = np.split(b["action"], np.cumsum(trace["lengths"])[:-1])
            scenes = b["seeds"]
            sc = score(trace, scale)
            for key in ("count", "binary", "reward", "baseline"):
                np.testing.assert_allclose(sc[key], a[key], atol=2e-12, rtol=0)
            if row:
                assert a["trajectory_sha"].item() == row["trajectory_sha"]
                assert str(b["commands"]) == row["commands"]
                adv = a["advantage"]
            counted = 0
            for i, (s, act) in enumerate(zip(unpack(trace), acts, strict=True)):
                n = len(act)
                hit = bool(trace["hit"][i])
                gap, dist, angle = geometry(s)
                cov = s[:, 8]
                idx = np.flatnonzero(cov[1:] >= 0.9) + 1
                yes = len(idx) > 0
                first = int(idx[0]) if yes else None
                bounds = np.arange(0, n, 8)
                eligible = bounds[cov[bounds] >= 0.9]
                common = {
                    "group": group,
                    "arm": arm,
                    "rnd": rnd,
                    "scene": int(scenes[i]),
                    "episode": len(epi),
                    "index": i,
                    "win": hit,
                }
                if group == "RL":
                    assert n == 300 or hit
                before = len(windows)
                run = longest = 0
                for t in bounds:
                    if cov[t] < 0.90:
                        run = 0
                        continue
                    j = t // 8
                    end = min(t + 8, n)
                    terminal = end == n
                    x = s[t : end + 1]
                    b0 = gap[t : end + 1]
                    flat = abs(cov[end] - cov[t]) < 1e-10
                    static = bool(np.max(np.abs(x[:, :3] - x[0, :3])) < 1e-7)
                    path = np.linalg.norm(np.diff(x[:, 3:5], axis=0), axis=1).sum()
                    travel = np.linalg.norm(x[-1, 3:5] - x[0, 3:5])
                    peak = np.max(x[:, 8])
                    rv = sc["reward"][j, i]
                    if not terminal and flat:
                        run += 1
                        longest = max(longest, run)
                        counted += 1
                    else:
                        run = 0
                    windows.append(
                        dict(
                            **common,
                            t=t,
                            H=n - t,
                            rem=300 - t,
                            first=t == eligible[0],
                            terminal=terminal,
                            flat=flat,
                            static=static,
                            span=np.ptp(x[:, 8]),
                            gap=gap[t],
                            gap_end=gap[end],
                            min_gap=b0.min(),
                            d=dist[t],
                            deg=angle[t] * 180 / np.pi,
                            delta_gap=gap[end] - gap[t],
                            path=path,
                            travel=travel,
                            peak=peak,
                            c=cov[t],
                            end=cov[end],
                            command=np.linalg.norm(act[t:end] - x[:-1, 3:5], axis=1).mean(),
                            reward=rv,
                            adv=adv[j, i] if row else np.nan,
                            early=bool(not terminal and cov[t + 4] - cov[t] > 0.001),
                            late_loss=bool(not terminal and cov[t + 4] - cov[end] > 0.001),
                            late_net=bool(
                                not terminal
                                and cov[t + 4] - cov[end] > 0.001
                                and cov[end] < cov[t] - 0.001
                            ),
                            edge=float(np.max(x[: min(5, len(x)), 8]) - cov[end]),
                        )
                    )
                w = windows[before:]
                nw = [o for o in w if not o["terminal"]]
                e = dict(
                    **common,
                    arrival=first,
                    n=n,
                    reach=yes,
                    peak=cov.max(),
                    anydec=bool(w),
                    nw=len(nw),
                    flats=sum(o["flat"] for o in nw),
                    longest=longest,
                    decisions=len(w),
                    late=(first >= 292 if yes else False),
                    firstdec=eligible[0] if len(eligible) else None,
                    immediate=bool(yes and first == n and hit),
                    hit_phase=n % 8 if hit else None,
                )
                if yes:
                    t = first
                    tt = min((t + 7) // 8 * 8, n)
                    e.update(
                        gap=gap[t],
                        d=dist[t],
                        deg=angle[t] * 180 / np.pi,
                        c=cov[t],
                        tail=n - t,
                        phase=t % 8,
                        remain=300 - t,
                        to_boundary=tt - t,
                        lost_before=bool(cov[tt] < 0.9),
                        hit_before=bool(tt == n and hit),
                        moved=np.linalg.norm(s[-1, :2] - s[t, :2]),
                        start_gap=gap[t],
                        min_after=gap[t:].min(),
                        fixed_after=bool(np.max(np.abs(s[t:, :3] - s[t, :3])) < 1e-7),
                    )
                epi.append(e)
            if row:
                assert counted == row["safety"]["flat90"]
    return pd.DataFrame(epi), pd.DataFrame(windows)


def report(episodes, windows):
    assert len(episodes) == 2640 and (episodes.group == "SFT").sum() == 400
    for name in ("SFT", "RL", "old"):
        a = episodes[(episodes.group == name) & episodes.reach]
        b = windows[(windows.group == name) & ~windows.terminal]
        z = b[b.flat]
        print(
            name,
            "reached 90%",
            len(a),
            "converted",
            a.win.sum(),
            "flat",
            len(z),
            "of",
            len(b),
            "flat inside successes",
            z.win.sum(),
            "of",
            b.win.sum(),
            "bad immediate credits",
            (z.reward.abs() > 1e-10).sum(),
        )
    r = episodes[episodes.group == "RL"]
    assert len(r) == 1728 and r.reach.sum() == 1216 and r.win.sum() == 660
    assert r.nw.sum() == 3347 and r.flats.sum() == 2047


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("fresh", "live", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    e, w = analyze(args.fresh, args.live)
    e.to_csv(args.work / "episodes.csv", index=False)
    w.to_csv(args.work / "intervals.csv", index=False)
    report(e, w)
