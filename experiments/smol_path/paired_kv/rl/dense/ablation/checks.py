"""Validate the two independent comparisons from receipts. Deep mode also opens private files."""

from design import LAM, NAMES, TESTS, audit_training, check_pairs, read, spec_for
from timing import RULE, summary


def tests(name):
    return [("eval", 40000), ("new", 40000)] if name.startswith("SFT-") else TESTS


def verify_report(r, step, tag, adaptive):
    first = 1000 if tag == "eval" else 73000
    assert r["step"] == step and r["adaptive"] == adaptive and r["gate"] == RULE
    assert len(r["blocks"]) == 10 and all(
        len(bytes.fromhex(b[k])) == 32
        for b in r["blocks"]
        for k in ("start_sha", "first_noise_sha", "first_plan_sha", "base_stream", "archive_sha")
    )
    rows = r["rows"]
    assert [x["seed"] for x in rows] == list(range(first, first + 100))
    assert all(
        0 <= x["coverage"] <= 1
        and x["success"] == (x["coverage"] > 0.95)
        and x["reach90"] == (x["coverage"] >= 0.90)
        and (x["success"] or x["steps"] == 300)
        and 1 <= x["steps"] <= 300
        and x["calls"] == x["k2"] + x["k4"] + x["k8"] + 1
        and (x["opportunity"] or not x["stall24"])
        for x in rows
    )
    assert adaptive or all(
        x["k2"] == x["k4"] == 0 and x["calls"] == (x["steps"] + 7) // 8 for x in rows
    )
    assert r["metrics"] == summary(rows)
    m = r["metrics"]
    assert r["summary"]["successes"] == m["successes"] and r["summary"]["coverage"] == m["peak"]
    assert len(bytes.fromhex(r["sha"])) == 32


def agree(x, y, same=False, exact=False):
    assert all(a["seed"] == b["seed"] for a, b in zip(x["rows"], y["rows"], strict=True))
    keys = ["start_sha", "first_noise_sha"]
    if "base_stream" in y["blocks"][0]:
        keys.append("base_stream")
    if same:
        assert x["sha"] == y["sha"]
        keys.append("first_plan_sha")
    for a, b in zip(x["blocks"], y["blocks"], strict=True):
        assert all(a[k] == b[k] for k in keys)
    if exact:
        for a, b in zip(x["rows"], y["rows"], strict=True):
            assert all(a[k] == b[k] for k in ("seed", "success", "steps", "outside"))
            assert abs(a["coverage"] - b["coverage"]) < 1e-9


def verify_stage(fresh, stage, code, *, final=False, deep=False):
    root = fresh / "rl4"
    ref = fresh / "rl3"
    assert stage in ("cadence", "g80", "g50") and (not deep or final)
    counts = {"episodes": 0, "updates": 0, "max_error": 0.0}
    models = NAMES + (["SFT-1000", "SFT-2000"] if stage == "cadence" else [])
    for name in models:
        source = (
            fresh / "study2" / name.replace("SFT-", "Hybrid-")
            if name.startswith("SFT-")
            else ref / name
        )
        spec = read(source / "spec.json")
        if stage != "cadence":
            d = root / stage / name
            if not (d / "spec.json").is_file():
                assert not final
                continue
            prior = spec
            spec = spec_for(prior, code, stage)
            assert read(d / "spec.json") == spec
            rows = read(d / "curve.json") if (d / "curve.json").is_file() else []
            check_pairs(rows, read(source / "curve.json"))
            counts["updates"] += len(rows)
            if final:
                rec = read(d / "complete.json")
                assert (
                    rec["spec"] == spec
                    and rec["step"] == len(rows) == 96
                    and rec["episodes"] == 3072
                )
                assert read(d / "restart.json")["restored"]
                if deep:
                    assert (d / "last.pt").samefile(d / "step-00096.pt") and not list(
                        d.glob("*.pending")
                    )
                    counts["max_error"] = max(
                        counts["max_error"], audit_training(root / stage, name, rows, LAM[stage])
                    )
        else:
            spec = dict(spec, evaluation_code=code)
        for tag, j in tests(name):
            path = f"{tag}-{j:05}.json"
            for mode in ("g95", "adaptive") if stage == "cadence" else (stage,):
                folder = root / mode / name
                if not (folder / path).is_file():
                    assert not final
                    continue
                r = read(folder / path)
                verify_report(r, j, tag, mode == "adaptive")
                assert r["spec"] == spec
                fixed = read(root / "g95" / name / path)
                agree(r, fixed, same=stage == "cadence")
                if mode == "g95":
                    agree(r, read(source / path), same=True, exact=True)
                if stage != "cadence":
                    assert j <= len(rows)
                    if final:
                        assert r["summary"] == (
                            rec["new"] if tag == "new" else rec["scores"][str(j)]
                        )
                        if j == 96:
                            assert rec["sha"] == r["sha"]
                if deep:
                    from cadence import verify_eval

                    verify_eval(
                        r,
                        folder,
                        spec,
                        j,
                        r["sha"],
                        1000 if tag == "eval" else 73000,
                        mode == "adaptive",
                    )
                counts["episodes"] += 100
    if final:
        assert counts["episodes"] == (4800 if stage == "cadence" else 2000)
        assert counts["updates"] == (0 if stage == "cadence" else 384)
    return counts
