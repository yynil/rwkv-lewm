"""A fixed 2 x 2 design. The control comes from dense D and the fixed-eight replay."""

import math
from pathlib import Path

from design import NAMES, TESTS, check_pairs, check_ref, read, sha
from fit_clock import design, provenance, sources

HERE = Path(__file__).resolve().parent
PREVIOUS = "b7cf77de5f9976c9fa9eed4716fe3a638a244850d33a11fd25e45c4da2df0902"
STAGES = ("clock", "local", "joint")
CELLS = ("g95", *STAGES)


def flags(cell):
    if cell not in CELLS:
        raise ValueError("Unknown cell")
    return cell in ("clock", "joint"), cell in ("local", "joint")


def fold(seed):
    info = read(HERE / "folds.json")[str(seed)]
    assert (
        info["source_seed"] == 3000 - seed != seed
        and info["rounds"] == [1, 24]
        and info["episodes"] == 1536
    )
    assert len(info["coeff"]) == 7 and all(math.isfinite(v) for v in info["coeff"])
    return info


def validate_folds(ref):
    for seed in (1000, 2000):
        info = fold(seed)
        assert provenance(sources(ref, seed)) == info["source"]

        def seeds(seed, n):
            start = 8_000_000 + seed * 1000
            return set(range(start, start + 8 * n))

        assert not seeds(info["source_seed"], 24) & (
            seeds(seed, 96) | set(range(1000, 1100)) | set(range(73000, 73100))
        )


def check_previous(fresh):
    ref = fresh / "rl3"
    prev = fresh / "rl4"
    check_ref(read(ref / "complete.json"))
    signature = sha(ref / "complete.json")
    done = read(prev / "complete.json")
    assert done == {
        "strict_pairs": True,
        "code": PREVIOUS,
        "stages": ["cadence", "g80", "g50"],
        "train_episodes": 24576,
        "archives": 768,
        "evaluations": 8800,
        "reference": signature,
        "iterations": 96,
    }
    for arm in done["stages"]:
        assert read(prev / f"{arm}.json") == {
            "code": PREVIOUS,
            "stage": arm,
            "strict_pairs": True,
            "prior": signature,
            "train_episodes": 0 if arm == "cadence" else 12288,
            "episodes": 4800 if arm == "cadence" else 2000,
        }
    validate_folds(ref)


def make_spec(ref, code, cell):
    clock, adaptive = flags(cell)
    assert cell in STAGES and ref["gae_lambda"] == 0.95 and ref["critic_remaining_time"]
    assert (
        ref["parent_step"],
        ref["interval"],
        ref["plan"],
        ref["batch"],
        ref["horizon"],
        ref["iterations"],
        ref["gamma"],
        ref["passes"],
    ) == (40000, 8, 50, 32, 300, 96, 1.0, 2)
    assert ref["reward"] == "sft_potential_v2" and ref["eval_steps"] == [24, 48, 72, 96]
    return dict(
        ref,
        code=code,
        paired_code=ref["code"],
        cell=cell,
        clock_fold=fold(ref["seed"]) if clock else None,
        gae_near=0.5 if adaptive else 0.95,
        coverage_gate=0.9,
        clock_role="fixed_prior_plus_trainable_residual" if clock else "original",
    )


def inputs(trace):
    import numpy as np

    count = trace["count"]
    t, i = np.where(count > 0)
    length = trace["lengths"]
    assert np.array_equal(count.sum(0), length)
    start = np.r_[0, np.cumsum(length + 1)[:-1]][i] + 8 * t
    result = np.zeros(count.shape, dtype=np.float64)
    result[t, i] = trace["state"][start, 8]
    return result


def fixed_prior(phi, count, coeff):
    import numpy as np

    if coeff is None:
        return phi.copy()
    valid = count > 0
    left = (300 - count.cumsum(0) + count)[valid]
    logits = design(phi[valid], left) @ np.asarray(coeff)
    result = np.zeros_like(phi)
    result[valid] = 1 / (1 + np.exp(-logits))
    return result


def motion(trace):
    import numpy as np
    from timing import outcome, summary

    seq = np.split(trace["state"], np.cumsum(trace["lengths"] + 1)[:-1])
    rows = []
    for s, win in zip(seq, trace["hit"], strict=True):
        k = len(s) - 1
        rows.append(
            dict(
                outcome(s, bool(win), np.arange(k) % 8 == 0),
                success=bool(win),
                coverage=float(s[1:, 8].max()),
                steps=k,
            )
        )
    return summary(rows)


def verify_credit(credit, coverage, cell, seed):
    """Independent dense TD recurrence in float64, including the shifted critic target."""
    import numpy as np

    clock, adaptive = flags(cell)
    c = {
        k: credit[k]
        for k in (
            "count",
            "baseline",
            "binary",
            "reward",
            "residual",
            "pre_update",
            "prior",
            "lam",
            "advantage",
            "start_coverage",
            "value_target",
            "residual_target",
        )
    }
    count = c["count"]
    live = count > 0
    assert count.shape[1] == 32 and live[0].all() and not (live[1:] & ~live[:-1]).any()
    assert all(a.shape == count.shape and np.isfinite(a).all() for a in c.values())
    assert np.array_equal(coverage, c["start_coverage"])
    lam = np.where((coverage >= 0.9) & adaptive, 0.50, 0.95) * live
    phi = c["baseline"]
    prior = fixed_prior(phi, count, fold(seed)["coeff"] if clock else None)
    p = (c["residual"] + prior) * live
    v = (p - phi) * live

    def eq(x, y):
        np.testing.assert_allclose(x, y, atol=1e-5, rtol=1e-5)

    eq(c["lam"], lam)
    eq(c["prior"], prior)
    eq(c["pre_update"][live], p[live])
    eq(c["reward"], c["binary"] + np.vstack((phi[1:], np.zeros_like(phi[:1]))) - phi)
    a = np.zeros_like(v)
    tail = nxt = np.zeros(v.shape[1])
    for t in reversed(range(len(v))):
        tail = (c["reward"][t] + nxt - v[t] + lam[t] * tail) * live[t]
        a[t] = tail
        nxt = v[t]
    expected = (a - a[live].mean()) / max(1e-5, a[live].std()) * live
    eq(c["advantage"], expected)
    eq(c["value_target"][live], (v + a)[live])
    eq(c["residual_target"][live], (p - prior + a)[live])
    return float(abs(expected - c["advantage"]).max())


def calibration_stats(credit):
    mask = credit["count"] > 0
    pred = credit["pre_update"].clip(0, 1).astype(float)
    y = credit["binary"].sum(0)[None, :]
    sq = (pred - y) ** 2
    near = mask & (credit["start_coverage"] >= 0.90)
    late = near & ((300 - credit["count"].cumsum(0) + credit["count"]) <= 24)
    return {
        key: {
            "n": int(test.sum()),
            "sse": float(sq[test].sum()),
            "pred": float(pred[test].sum()),
            "wins": int((y * test).sum()),
        }
        for key, test in (("near", near), ("late", late))
    }


def verify_rows(fresh, stage, name, rows):
    ref = fresh / "rl3" / name
    check_pairs(rows, read(ref / "curve.json"))
    for row in rows:
        m = row["motion"]
        s = row["safety"]
        assert m["n"] == 32 and m["successes"] == s["converted"] and m["reach90"] == s["peak90"]
        assert 0 <= m["stall24"] <= m["opportunity"] <= m["reach90"] <= 32
        assert 0 <= m["slip"] <= m["reach90"] and m["k2"] == m["k4"] == 0
        assert row["active"] == m["calls"] and abs(m["peak"] - row["train"]["coverage"]) < 1e-8
        assert 0 <= row["credit_error"] <= 5e-5
        assert 0 <= row["clock"]["late"]["n"] <= row["clock"]["near"]["n"] <= row["active"]
        for block in row["clock"].values():
            assert 0 <= block["sse"] <= block["n"] and 0 <= block["wins"] <= block["n"]
    if rows:
        proof = read(fresh / "rl5" / stage / name / "first.json")
        orig = read(ref / "first.json")
        assert all(
            proof[k] == orig[k]
            for k in (
                "parent",
                "common_draws",
                "stream",
                "jitter",
                "commands",
                "normalized",
                "decisions",
                "sample",
                "rewards",
            )
        )


def audit_one(path, row, stage, spec):
    import numpy as np
    from integrity import measure
    from reward import Scale, score

    f = path / f"round-{row['step']:05d}.npz"
    l = f.with_suffix(".credit.npz")
    assert sha(f) == row["trajectory_sha"] and sha(l) == row["credit_sha"]
    with np.load(f, allow_pickle=False) as src, np.load(l, allow_pickle=False) as ledger:
        trace = {k: src[k] for k in ("state", "seeds", "lengths", "count", "binary", "hit")}
        assert (
            int(src["round"]) == row["step"]
            and str(src["method"]) == spec["method"]
            and int(src["seed"]) == spec["seed"]
        )
        assert all(
            str(src[k]) == row[k]
            for k in (
                "stream",
                "common_draws",
                "jitter",
                "commands",
                "sample",
                "normalized",
                "decisions",
            )
        )
        base = 8000000 + spec["seed"] * 1000 + (row["step"] - 1) * 8
        np.testing.assert_array_equal(trace["seeds"], base + np.arange(32) // 4)
        assert (
            str(ledger["cell"]) == stage and str(ledger["trajectory_sha"]) == row["trajectory_sha"]
        )
        val = score(trace, Scale(**spec["scale"]))
        for k in val:
            np.testing.assert_allclose(ledger[k], val[k], rtol=0, atol=2e-12)
        for k in ("count", "binary"):
            np.testing.assert_array_equal(trace[k], val[k])
        assert motion(trace) == row["motion"] and measure(trace, val) == row["safety"]
        assert calibration_stats(ledger) == row["clock"]
        error = verify_credit(ledger, inputs(trace), stage, spec["seed"])
        assert abs(error - row["credit_error"]) < 1e-10
        return error


def verify_stage(fresh, stage, code, *, final=False, deep=False):
    from checks import agree, verify_report

    assert stage in STAGES and (not deep or final)
    count = {"episodes": 0, "updates": 0, "max_error": 0.0}
    for name in NAMES:
        folder = fresh / "rl5" / stage / name
        original = fresh / "rl3" / name
        if not (folder / "spec.json").is_file():
            assert not final
            continue
        spec = make_spec(read(original / "spec.json"), code, stage)
        assert read(folder / "spec.json") == spec
        rows = read(folder / "curve.json") if (folder / "curve.json").exists() else []
        verify_rows(fresh, stage, name, rows)
        count["updates"] += len(rows)
        if final:
            rec = read(folder / "complete.json")
            assert (
                rec["spec"] == spec and rec["step"] == len(rows) == 96 and rec["episodes"] == 3072
            )
            assert read(folder / "restart.json")["restored"] and rec["env_steps"] == sum(
                r["train"]["steps"] for r in rows
            )
            if deep:
                assert (folder / "last.pt").samefile(folder / "step-00096.pt") and not list(
                    folder.glob("*.pending")
                )
                path = folder.parent / "training" / name
                assert len(list(path.glob("round-*.npz"))) == 192
                for row in rows:
                    count["max_error"] = max(count["max_error"], audit_one(path, row, stage, spec))
        for tag, j in TESTS:
            key = f"{tag}-{j:05d}.json"
            if not (folder / key).is_file():
                assert not final
                continue
            report = read(folder / key)
            assert report["spec"] == spec and j <= len(rows)
            verify_report(report, j, tag, False)
            fixed = read(fresh / "rl4" / "g95" / name / key)
            verify_report(fixed, j, tag, False)
            agree(fixed, read(original / key), same=True, exact=True)
            agree(report, fixed)
            if final:
                assert report["summary"] == (rec["new"] if tag == "new" else rec["scores"][str(j)])
                if j == 96:
                    assert report["sha"] == rec["sha"]
            if deep:
                from cadence import verify_eval

                verify_eval(
                    report, folder, spec, j, report["sha"], 1000 if tag == "eval" else 73000, False
                )
            count["episodes"] += 100
    if final:
        assert count["episodes"] == 2000 and count["updates"] == 384
    return count
