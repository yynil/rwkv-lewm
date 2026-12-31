"""Pre-registered success replay, positive group credit and per-draw ratio arms."""

import json
from design import NAMES, TESTS, check_pairs, check_ref, read, sha, verify_credit
import replay

PREVIOUS = "b7cf77de5f9976c9fa9eed4716fe3a638a244850d33a11fd25e45c4da2df0902"
STAGES = ("B", "C", "D")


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


def make_spec(ref, code, cell):
    assert cell in STAGES and ref["gae_lambda"] == 0.95 and ref["critic_remaining_time"]
    assert ref["iterations"] == 96 and ref["parent_step"] == 40000 and ref["batch"] == 32
    assert (
        ref["group"] == 4 and ref["interval"] == 8 and ref["plan"] == 50 and ref["flow_draws"] == 4
    )
    assert ref["passes"] == 2 and ref["reward"] == "sft_potential_v2" and ref["gamma"] == 1.0
    spec = dict(ref, code=code, paired_code=ref["code"], cell=cell, stream_family=ref["method"])
    if cell == "D":
        return dict(spec, score="per_draw_flow_ratio", trust_region="PPO_clip")
    return dict(
        spec,
        critic_lr=None,
        critic_remaining_time=False,
        gae_lambda=None,
        gamma=None,
        clip=None,
        flow_draws=1,
        advantage="success" if cell == "B" else "positive_group_success",
        reward="terminal_success_only",
        diagnostic_reward=ref["reward"],
        score="supervised_CFM",
        demo_fraction=0.5,
        online_fraction=0.25,
        archive_fraction=0.25,
        history_stride=replay.REPLAY_INTERVAL,
        demo_batches=replay.DEMO_BATCHES,
        taps=replay.TAPS,
        archived_training="rl3",
    )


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


def check_streams(stage, rows, ref):
    if stage == "D":
        check_pairs(rows, ref)
    assert stage in STAGES and len(rows) <= 96 and len(ref) == 96
    for i, (r, t) in enumerate(zip(rows, ref), 1):
        assert i == r["step"] == t["step"]
        match = ["stream", "common_draws", "jitter"]
        if i == 1:
            match += ["commands", "decisions", "normalized", "sample", "rewards"]
        assert all(r[k] == t[k] for k in match)
        s = r["safety"]
        assert (
            r["train"]["n"] == 32 and r["train"]["successes"] == s["converted"] <= s["peak90"] <= 32
        )
        assert r["train"]["rate"] == r["mean_return"] == s["converted"] / 32
        assert len(r["epochs"]) == 2 and r["active"] == 32 + s["nonterminal"]
        assert not (s["bad_pose"] or s["false_win"]) and s["max_imbalance"] <= 2e-12
        assert json.dumps(r, allow_nan=False)
        if stage == "D":
            assert "critic" in r and all("critic_grad" in e for e in r["epochs"])
        else:
            assert "critic" not in r and all(
                "critic_grad" not in e and e["loss"] >= 0 for e in r["epochs"]
            )
            assert r["archive_sha"] == t["trajectory_sha"]
            assert (
                0 <= r["positive"] <= s["converted"]
                and 0 <= r["historical"] <= t["train"]["successes"]
            )
            assert r["demo_mass"] == 1 - 0.25 * (r["positive"] > 0) - 0.25 * (r["historical"] > 0)
            if stage == "B":
                assert (
                    r["positive"] == s["converted"] and r["historical"] == t["train"]["successes"]
                )


def verify_rows(fresh, stage, name, rows):
    ref = fresh / "rl3" / name
    check_streams(stage, rows, read(ref / "curve.json"))
    earlier = read(fresh / "rl6" / "B" / name / "curve.json") if stage == "C" else []
    for row in rows:
        m = row["motion"]
        s = row["safety"]
        assert m["n"] == 32 and m["successes"] == s["converted"] and m["reach90"] == s["peak90"]
        assert 0 <= m["stall24"] <= m["opportunity"] <= m["reach90"] <= 32
        assert 0 <= m["slip"] <= m["reach90"] and m["k2"] == m["k4"] == 0
        assert row["active"] == m["calls"] and abs(m["peak"] - row["train"]["coverage"]) < 1e-8

        assert 0 <= row["credit_error"] < (0.001 if stage != "D" else 5e-5)
        if stage != "D":
            assert (
                len(bytes.fromhex(row["demo_sha"])) == len(bytes.fromhex(row["cfm_draw_sha"])) == 32
            )
            if stage == "C":
                other = earlier[row["step"] - 1]
                assert all(
                    row[k] == other[k]
                    for k in (
                        "cfm_draw_sha",
                        "demo_sha",
                        "archive_sha",
                        "stream",
                        "common_draws",
                        "jitter",
                    )
                )
    if rows:
        proof = read(fresh / "rl6" / stage / name / "first.json")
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

        if stage == "D":
            error = verify_credit(ledger, 0.95)
            assert abs(error - row["credit_error"]) < 1e-10
            return error
        assert "pre_update" not in ledger and "advantage" not in ledger
        old_file = path.parents[3] / "rl3" / "training" / path.name / f.name
        assert sha(old_file) == row["archive_sha"]
        with np.load(old_file, allow_pickle=False) as old:
            replay.check_archive(old, spec["seed"], row["step"], spec["method"])
            fields, stats = replay.evidence(
                stage, spec["seed"], row["step"], trace["hit"], old["hit"], row["archive_sha"]
            )
            for k, value in fields.items():
                np.testing.assert_array_equal(ledger[k], value)
            assert all(row[k] == value for k, value in stats.items())
            for wins, key in ((trace["hit"], "win_weight"), (old["hit"], "archive_weight")):
                # Independent scalar leave-one-group reconstruction.
                arr = np.array(
                    [
                        float(win)
                        * (1 if stage == "B" else (4 - sum(wins[i // 4 * 4 : i // 4 * 4 + 4])) / 4)
                        for i, win in enumerate(wins)
                    ]
                )
                np.testing.assert_allclose(
                    ledger[key], arr / max(arr.sum(), 1e-12), atol=1e-12, rtol=0
                )
            return row["credit_error"]


def verify_stage(fresh, stage, code, *, final=False, deep=False):
    from checks import agree, verify_report

    assert stage in STAGES and (not deep or final)
    count = {"episodes": 0, "updates": 0, "max_error": 0.0}
    for name in NAMES:
        folder = fresh / "rl6" / stage / name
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
