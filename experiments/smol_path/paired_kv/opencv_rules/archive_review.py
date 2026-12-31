"""Archive-only PushT contact analysis. No per-episode data appear in the output."""

import numpy as np
from pathlib import Path
import sys
import json


def med(x):
    return np.round(np.percentile(x, [10, 50, 90]), 7).tolist() if len(x) else None


def analyse(root):
    pos = []
    endpoints = []
    hist = np.zeros((2, 4), np.int64)
    sources = set()
    for folder in sorted((root / "training").glob("*-?000")):
        if (root / "STOP").exists() or (root.parent / "STOP").exists():
            raise RuntimeError("Paused")
        records = json.loads((root / folder.name / "curve.json").read_bytes())
        assert len(records) == 96
        for r in records:
            j = r["step"]
            file = folder / f"round-{j:05}.npz"
            with np.load(file, allow_pickle=False) as f:
                length = f["lengths"]
                seed = f["seeds"]
                hit = f["hit"]
                st = f["state"]
                command = f["action"]
                assert len(length) == 32 and np.array_equal(
                    seed,
                    8000000
                    + int(folder.name.split("-")[1]) * 1000
                    + (j - 1) * 8
                    + np.arange(32) // 4,
                )
                assert len(st) == length.sum() + 32 and len(command) == length.sum()
                assert str(f["commands"]) == r["commands"] and str(f["stream"]) == r["stream"]
                assert np.array_equal(st[np.cumsum(length + 1) - 1, 8] > 0.95, hit)
                assert hit.sum() == r["train"]["successes"] and int(f["round"]) == j
                assert not np.isin(seed, np.r_[1000:1100, 73000:73100]).any()
                sources.update(seed.tolist())
            idx = np.arange(len(command)) + np.repeat(np.arange(32), length)
            win = np.repeat(hit, length)
            a, b = st[idx, :], st[idx + 1, :]
            angle = a[:, 2]
            rot = np.exp(1j * angle)
            dtheta = b[:, 2] - angle
            p = a[:, 3] + 1j * a[:, 4]
            q = b[:, 3] + 1j * b[:, 4]
            body = a[:, 0] + 1j * a[:, 1]
            loc = (p - body) / rot
            u = (q - p) / rot
            output = command[:, 0] + 1j * command[:, 1]
            center = body + 45j * rot
            dc = ((b[:, 0] + 1j * b[:, 1] + 45j * np.exp(1j * b[:, 2])) - center) / rot
            goal = a[:, 5] + 1j * a[:, 6] + 45j * np.exp(1j * a[:, 7])
            dist = abs(center - goal)
            ang = abs(np.angle(np.exp(1j * (angle - a[:, 7]))))
            cx, cy = loc.real, loc.imag
            face = np.zeros(len(loc), np.int8)
            n = np.zeros(len(loc), complex)

            def setface(mask, k, d, face=face, n=n):
                face[mask] = k
                n[mask] = d[mask] if np.ndim(d) else d

            setface((np.abs(cx) < 58) & (abs(cy + 15) < 2), 1, 1j)
            setface((np.abs(cx) > 32) & (abs(cx) < 58) & (abs(cy - 45) < 2), 2, -1j)
            setface((abs(abs(cx) - 75) < 2) & (cy >= 2) & (cy <= 28), 3, -np.sign(cx))
            setface((abs(abs(cx) - 30) < 2) & (cy > 47) & (cy < 118), 4, -np.sign(cx))
            setface((np.abs(cx) < 13) & (abs(cy - 135) < 2), 5, -1j)
            lever = ((loc - 45j).conj() * n).imag
            dp = (dc * n.conj()).real
            push = (u * n.conj()).real
            moving = abs(dc) + abs(dtheta) * 40 > 0.12
            close = a[:, 8] >= 0.9
            pos.append(
                np.column_stack(
                    [
                        face,
                        lever,
                        dp,
                        push,
                        dtheta,
                        abs(q - p),
                        abs(output - p),
                        np.hypot(a[:, 9], a[:, 10]),
                        win,
                        a[:, 8],
                        b[:, 8],
                        dist,
                        ang,
                        abs(dc),
                        moving,
                    ]
                )
            )
            end = np.cumsum(length) - 1
            best = np.maximum.reduceat(b[:, 8], np.r_[0, end[:-1] + 1])
            assert int((best >= 0.9).sum()) == r["safety"]["peak90"]
            start = 0
            for k, goal_i in enumerate(end):
                goal_i = int(goal_i)
                rg = slice(start, goal_i + 1)
                if best[k] >= 0.9:
                    first = start + np.argmax(b[rg, 8] >= 0.9)
                    near = slice(first + 1, goal_i + 1)
                    sz = goal_i - first
                    early = sz >= 24
                    slip = bool((b[near, 8] < 0.9).any())
                    high = (
                        close[near]
                        & (b[near, 8] >= 0.9)
                        & (abs(dc[near]) < 1e-7)
                        & (abs(dtheta[near]) < 1e-7)
                    )
                    idle = bool(
                        len(high) >= 24
                        and np.any(
                            np.convolve(high.astype(int), np.ones(24, int), "valid") == 24
                        )
                    )
                    hist[int(hit[k])] += np.array([1, slip, early, idle])
                eq = st[goal_i + k + 1]
                final_angle = abs(np.angle(np.exp(1j * (eq[2] - eq[7]))))
                final_dist = abs(eq[0] + 1j * eq[1] + 45j * np.exp(1j * eq[2]) - goal[goal_i])
                endpoints.append(
                    [hit[k], best[k], eq[8], final_dist, np.degrees(final_angle), length[k]]
                )
                start = goal_i + 1
        print("read", folder.name, len(records), "batches", flush=True, file=sys.stderr)
    f, l, d, y, t, s, c, v, h, a, b, r, angle, m, moving = np.vstack(pos).T
    win, peak, end, dist, theta, steps = np.array(endpoints).T
    out = dict(
        episodes=len(win),
        wins=int(win.sum()),
        actions=len(f),
        starts=len(sources),
        near_counts=hist.tolist(),
        near_steps={},
        contacts={},
    )
    for key, sel in [("won", win > 0), ("near_miss", (win == 0) & (peak >= 0.9))]:
        out[key] = dict(
            n=int(sel.sum()),
            peak=med(peak[sel]),
            end_cm_error=med(dist[sel]),
            end_deg=med(theta[sel]),
            steps=med(steps[sel]),
        )
    for name, ix in [
        ("won", (h == 1) & (a >= 0.90)),
        ("lost", (h == 0) & (a >= 0.90)),
        ("crossing", (b > 0.95)),
        ("crossed90", (b > 0.95) & (a >= 0.90)),
    ]:
        valid = ix & (moving > 0)
        out["near_steps"][name] = dict(
            n=int(ix.sum()),
            moving=int(valid.sum()),
            command=med(c[valid]),
            pusher=med(s[valid]),
            translation=med(m[valid]),
            rotation_deg=med(np.abs(np.degrees(t[valid]))),
            before=med(a[valid]),
        )
    for k in range(1, 6):
        idx = (f == k) & (y > 0.8) & (y < 12) & (d > 0.25) & (abs(l) > 4) & (abs(t) > 0.0001)
        out["contacts"][k] = dict(
            n=int(idx.sum()),
            direction_agree=float(np.mean((t * l)[idx] > 0)),
            turn_per_unit_lever=med(t[idx] / (l[idx] * d[idx])),
            stroke_ratio=med(d[idx] / y[idx]),
            median_lever=med(abs(l[idx])),
        )
    ix = (v < 1) & (c > 6) & (c < 120)
    out["pusher_fraction_from_rest"] = med(s[ix] / c[ix])
    # Use the direction-symmetric lever arm. Measure central contact statistics,
    # not table-specific trajectories. Unobserved or thin cells stay empty.
    tab = []
    good = (f > 0) & (y > 0.8) & (y < 12) & (d > 0.25) & (abs(l) > 4) & (abs(t) > 0.0001)
    for face in range(1, 6):
        for lo in range(0, 75, 5):
            for slow, shigh in ((0.8, 3.0), (3.0, 6.0), (6.0, 12.0)):
                ii = (
                    good
                    & (f == face)
                    & (abs(l) >= lo)
                    & (abs(l) < lo + 5)
                    & (y >= slow)
                    & (y < shigh)
                )
                if ii.sum() < 100:
                    continue
                tab.append(
                    dict(
                        face=face,
                        lever_min=lo,
                        stroke_min=slow,
                        n=int(ii.sum()),
                        median_lever=round(float(np.median(abs(l[ii]))), 3),
                        translate_fraction=med(d[ii] / y[ii]),
                        turn_per_unit_lever=med(t[ii] / (l[ii] * d[ii])),
                        sign_agreement=round(float(np.mean(t[ii] * l[ii] > 0)), 6),
                    )
                )
    out["contact_bins"] = tab
    out["sign_fraction"] = round(float(np.mean(t[good] * l[good] > 0)), 7)
    out["admitted"] = int(good.sum())
    out["turn_gain"] = med(t[good] / (l[good] * d[good]))
    out["settled"] = {}
    for key, ix in [("won", h == 1), ("lost", h == 0)]:
        ix = ix & (a >= 0.9)
        out["settled"][key] = dict(
            steps=int(ix.sum()),
            back_more_1pct=int((ix & (b < a - 0.01)).sum()),
            improved_more_1pct=int((ix & (b > a + 0.01)).sum()),
            stationary=int((ix & (m < 1e-7) & (abs(t) < 1e-7)).sum()),
        )
    print(json.dumps(out, allow_nan=False), flush=True)


if __name__ == "__main__":
    analyse(Path(sys.argv[1]))
