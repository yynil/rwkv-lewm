"""Audit local rewards, actual update coefficients and 50-command exposure. CPU only."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import expert
import numpy as np
from replay import weights
from reward import Scale, geometry, score


def geometry_rule(s):
    center = s[:, 0] + 1j * s[:, 1] + 45j * np.exp(1j * s[:, 2])
    target = s[:, 5] + 1j * s[:, 6] + 45j * np.exp(1j * s[:, 7])
    np.testing.assert_allclose(target, expert.GOAL, atol=1e-9, rtol=0)
    theta = np.angle(np.exp(1j * (s[:, 7] - s[:, 2])))
    return np.hypot(abs(center - target), expert.LENGTH * theta)


def credit(z):
    count = z["count"]
    valid = count > 0
    v = z["pre_update"].astype(float) * valid
    phi = z["baseline"]

    def follow(x):
        return np.vstack([x[1:], np.zeros_like(x[:1])])

    td = z["binary"] + follow(v) - v
    np.testing.assert_allclose(td, z["reward"] + follow(v - phi) - (v - phi), rtol=0, atol=2e-12)

    def advantages(lam):
        a = np.zeros_like(td)
        tail = 0
        for j in reversed(range(len(a))):
            a[j] = tail = (td[j] + lam * tail) * valid[j]
        return a, (a - a[valid].mean()) / max(a[valid].std(), 1e-5) * valid

    lam = {"FPO": 0.95, "g80": 0.8, "g50": 0.5, "D": 0.95}[str(z["arm"])]
    a, adv = advantages(lam)
    np.testing.assert_allclose(z["advantage"][valid], adv[valid], rtol=0, atol=1e-5)
    np.testing.assert_allclose(z["value_target"][valid], (v - phi + a)[valid], rtol=0, atol=1e-5)
    return a, td


def exposure(lengths, weight, idx, t, stride):
    # Sum exactly the coefficients on all executed targets of one 8-action decision.
    # Windows starting at t-48, ..., t may supervise overlapping parts of this decision.
    mass = np.zeros(len(t))
    slots = np.zeros(len(t), int)
    n = lengths[idx]
    for back in range(0, 50, 8):
        start = t - back
        k = np.maximum(0, np.minimum(50, n - start))
        ok = (start >= 0) & (start % stride == 0) & (weight[idx] > 0)
        covered = np.maximum(0, np.minimum(np.minimum(n - t, 8), 50 - back))
        mass += ok * weight[idx] / ((n + stride - 1) // stride) * covered / np.maximum(1, k)
        slots += ok * covered
    if weight.any():
        np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-12, rtol=0)
    return mass, slots


def batch(path):
    z = dict(np.load(path, allow_pickle=False))
    arm = str(z["arm"])
    assert int(z["seed"]) in (1000, 2000)
    j = int(z["round"])
    lengths = z["lengths"]
    y = z["hit"]
    count = z["count"]
    s = z["state"]
    valid = count > 0
    b, i = np.where(valid)
    t = 8 * b
    base = np.r_[0, np.cumsum(lengths + 1)[:-1]]
    st = base[i] + t
    en = st + count[b, i]
    terminal = en == base[i] + lengths[i]
    nt = ~terminal
    assert (count[b[nt], i[nt]] == 8).all()
    assert len(y) == 32 and len(s) == sum(lengths) + 32
    assert np.isfinite(s).all() and np.isfinite(z["action"]).all()
    r = score(z, Scale(**json.loads(str(z["scale"]))))
    for key in ("count", "reward", "binary", "baseline"):
        np.testing.assert_allclose(r[key], z[key], rtol=0, atol=2e-12)
    np.testing.assert_array_equal(y, z["reward"].sum(0) > 0)
    rw = z["reward"][b, i]
    _gg, dd, aa = geometry(s)
    ee = geometry_rule(s)
    cov = s[st, 8]
    final = s[en, 8]
    dc = final - cov
    ddiff = dd[en] - dd[st]
    da = aa[en] - aa[st]
    de = ee[en] - ee[st]
    pos = (rw > 1e-8) & nt
    high = cov >= 0.90
    drop = (dc < -0.001) & nt
    strict = drop & (ddiff >= 0) & (da >= 0)
    bad = high & strict
    peak = np.maximum.reduce([s[np.minimum(st + k, en), 8] for k in range(9)])
    overshoot = nt & (peak >= 0.90) & (peak - final >= 0.02) & (final < 0.90)
    unsafe = pos & overshoot
    part = r["components"][en] - r["components"][st]
    np.testing.assert_allclose(part[nt].sum(1), rw[nt], atol=2e-12, rtol=0)
    stable = nt & (
        np.maximum.reduce(
            [abs(s[np.minimum(st + k, en), :3] - s[st, :3]).max(1) for k in range(1, 9)]
        )
        < 1e-8
    )
    stall = (lengths[i] - t >= 24) & high & nt
    for k in range(1, 25):
        a = s[np.minimum(st + k, base[i] + lengths[i])]
        stall &= (abs(a[:, :3] - s[st, :3]).max(1) < 1e-8) & (a[:, 8] >= 0.9)
    tallies = Counter()
    coeff = np.zeros_like(rw)
    a_raw, td = np.zeros_like(rw), np.zeros_like(rw)
    pose = np.zeros_like(rw)
    slots = np.zeros_like(t)
    if arm in ("B", "C"):
        w = weights(arm, y)
        np.testing.assert_allclose(w, z["win_weight"], rtol=0, atol=1e-12)
        ref = path.with_name(path.name.replace(arm + "_", "FPO_", 1))
        with np.load(ref, allow_pickle=False) as old:
            assert str(old["trajectory_sha"]) == str(z["archive_sha"])
            np.testing.assert_array_equal(old["seeds"], z["seeds"])
            np.testing.assert_allclose(weights(arm, old["hit"]), z["archive_weight"], atol=1e-12)
        coeff = w[i]
        assert not np.any((coeff > 0) & ~y[i])
        pose, slots = exposure(lengths, w, i, t, 8)
    else:
        raw, td0 = credit(z)
        coeff = z["advantage"][b, i]
        a_raw = raw[b, i]
        td = td0[b, i]
        if arm == "FPO":
            terminal_b = (lengths[i] - 1) // 8
            last = td0[terminal_b, i] * np.power(0.95, terminal_b - b)
            tallies["bad_flipped_final"] = int((bad & (a_raw > 0) & (a_raw - last <= 0)).sum())
            tallies["bad_pos_negtd"] = int((bad & (coeff > 0) & (td <= 0)).sum())
            tallies["bad_flipped_norm"] = int((bad & (coeff > 0) & (a_raw <= 0)).sum())
        for key in ("B", "C"):
            ww = weights(key, y)
            m, _v = exposure(lengths, ww, i, t, 40)
            for label, mask in [
                ("bad", bad),
                ("strict", strict),
                ("drop90", high & drop),
                ("stall", stall),
                ("backslide", high & drop & (dc < -0.02)),
            ]:
                tallies["archive_" + key + "_" + label] = int((mask & (ww[i] > 0)).sum())
                tallies["archive_" + key + "_mass_" + label] = float(m[mask].sum())
    trained = coeff > 0
    tallies.update(
        batches=1,
        episodes=len(lengths),
        actions=int(lengths.sum()),
        wins=int(y.sum()),
        decisions=len(i),
        nonterminal=int(nt.sum()),
    )
    for lab, m in [
        ("strict", strict),
        ("bad", bad),
        ("drop90", high & drop),
        ("stall", stall),
        ("overshoot", overshoot),
        ("backslide", high & drop & (dc < -0.02)),
        ("positive", pos),
        ("high", high & nt),
        ("posdrop", pos & drop),
        ("fargoal", pos & drop & (de >= 1)),
        ("late", pos & high & (t >= 272)),
        ("wrongE", pos & (de >= 1)),
        ("credit", nt),
        ("highGain", nt & high & (dc > 0.001)),
        ("dormant", nt & stable),
    ]:
        tallies[lab] = int(m.sum())
        tallies[lab + "_episodes"] = len(np.unique(i[m]))
        tallies[lab + "_rpos"] = int((m & pos).sum())
        tallies[lab + "_rneg"] = int((m & (rw < -1e-8)).sum())
        tallies[lab + "_won"] = int((m & y[i]).sum())
        tallies[lab + "_trained"] = int((m & trained).sum())
        tallies[lab + "_trained_eps"] = len(np.unique(i[m & trained]))
        tallies[lab + "_trained_failed"] = int((m & trained & ~y[i]).sum())
        tallies[lab + "_rawpos"] = int((m & (a_raw > 0)).sum())
        tallies[lab + "_tdpos"] = int((m & (td > 0)).sum())
        tallies[lab + "_slots"] = int(slots[m].sum())
        tallies[lab + "_mass"] = float(pose[m].sum())
    for key, m in [
        ("all", nt),
        ("strictpos", pos & strict),
        ("high", high & nt),
        ("paid90", high & drop & pos),
        ("highpos", high & pos),
        ("drop", drop & pos),
        ("eplusdrop", pos & drop & (de > 1)),
        ("over", unsafe),
        ("badwin", bad & trained),
        ("backslidewin", high & drop & (dc < -0.02) & trained),
        ("paid_dangle", pos & drop & (da < 0)),
        ("paid_ddist", pos & drop & (ddiff < 0)),
        ("strong", pos & drop & (dc <= -0.02)),
        ("slip", pos & high & (final < 0.9)),
        ("rew_ee", pos & (de > 1) & high),
        ("pree", pos & (t >= 272)),
        ("pread", pos & (t >= 272) & (cov >= 0.80)),
        ("pred", pos & (t >= 272) & (cov >= 0.90)),
        ("posfinal", pos & (final >= 0.90)),
        ("overshootlate", unsafe & (t >= 272)),
        ("overshootlateany", overshoot & (t >= 272)),
        ("paystall", pos & stall),
        ("severe", bad & trained & (dc < -0.02)),
        ("alloutcome", y[i]),
        ("failurepositive", pos & ~y[i]),
        ("trainpos", trained),
        ("terminal", terminal),
    ]:
        tallies[key + "_n"] = int(m.sum())
        tallies[key + "_epi"] = len(np.unique(i[m]))
    if arm in ("B", "C"):
        tallies["total_slots"] = int(slots.sum())
    assert not np.any(strict & pos)
    keys = {
        "late": pos & (t >= 272) & (cov >= 0.8),
        "peak": unsafe,
        "harm": bad & trained,
        "mix": pos & drop & high,
        "conflict": pos & drop & (de >= 1) & (dc < -0.02),
        "wide": pos & (t >= 272) & (cov < 0.8),
    }
    # First qualifying occurrence per episode and stratum. All high-coverage compensation events.
    events = {}
    for label, mask in keys.items():
        ind = np.flatnonzero(mask)
        if label != "mix":
            ind = ind[np.unique(i[ind], return_index=True)[1]]
        for k in ind:
            events.setdefault(k, []).append(label)
    out = []
    for k, labs in events.items():
        out.append(
            {
                "batch": path.stem,
                "i": int(i[k]),
                "t": int(t[k]),
                "kind": labs,
                "win": bool(y[i[k]]),
                "seed": int(z["seeds"][i[k]]),
                "init": float(cov[k]),
                "peak": float(peak[k]),
                "end": float(final[k]),
                "dE": float(de[k]),
                "E0": float(ee[st[k]]),
                "dd": float(ddiff[k]),
                "da": float(np.degrees(da[k])),
                "r": float(rw[k]),
                "coef": float(coeff[k]),
                "raw": float(a_raw[k]),
                "td": float(td[k]),
                "mass": float(pose[k]),
                "slots": int(slots[k]),
                "parts": part[k].tolist(),
            }
        )
    return {
        "arm": arm,
        "run": path.stem.split("_")[1],
        "j": j,
        "stats": dict(tallies),
        "events": out,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scratch", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arms", nargs="+")
    p.add_argument("-j", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.arms:
        arm, a, b = spec.split(":")
        paths = [
            args.scratch / f"{arm}_{run}_{j:03d}.npz"
            for j in range(int(a), int(b) + 1)
            for run in ("D-1000", "Drep-1000", "D-2000", "Drep-2000")
        ]
        assert all(q.exists() for q in paths)
        with ProcessPoolExecutor(max_workers=args.j) as ex:
            results = list(ex.map(batch, paths, chunksize=3))
        stats = Counter()
        for res in results:
            stats.update(res["stats"])
        key = spec.replace(":", "_")
        (args.out / (key + ".json")).write_text(json.dumps(results, allow_nan=False))
        (args.out / (key + ".stats")).write_text(json.dumps(dict(stats), indent=2))
        print(
            key,
            {
                k: stats[k]
                for k in (
                    "episodes",
                    "actions",
                    "wins",
                    "decisions",
                    "positive",
                    "bad",
                    "bad_trained",
                    "paid90_n",
                    "over_epi",
                    "badwin_epi",
                    "conflict_epi",
                    "pread_epi",
                    "pree_epi",
                )
            },
            Counter(label for res in results for ev in res["events"] for label in ev["kind"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
