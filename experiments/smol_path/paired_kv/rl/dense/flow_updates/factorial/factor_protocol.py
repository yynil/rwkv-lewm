"""Immutable 2x2 settings and checks shared by the workers and offline analysis."""

from design import NAMES, TESTS, read, sha
import flow_protocol as previous

PREVIOUS = previous.PREVIOUS
FLOW = "f6ed86fa53f23f6515a1a9ecc5908461d288c273cb1774915e3537bbeb707175"
SFT = "6f429357f62cab1faf6ef0c3991c3f3d8568dddaa9a0e9506fccdc511532c418"
CELLS = {
    "full50": (False, 50),
    "frozen50": (True, 50),
    "full8": (False, 8),
    "frozen8": (True, 8),
}
STAGES = tuple(CELLS)
PAIR = ("cfm_draw_sha", "demo_sha", "archive_sha", "stream", "common_draws", "jitter")
FIRST = ("commands", "normalized", "decisions", "sample", "rewards")
SMALL, FULL = 3273552, 99880992


def options(cell):
    return CELLS[cell]


def small_keys():
    """Name-based allowlist for the exact complement of the 129-tensor swap."""
    head = [
        "state_proj",
        "action_in_proj",
        "action_out_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
    ]
    return {f"{name}.{attr}" for name in head for attr in ("weight", "bias")} | {
        f"vlm_with_expert.lm_expert.layers.{i}.self_attn.{p}_proj.weight"
        for i in range(1, 16, 2)
        for p in ("k", "v")
    }


def check_layout(params):
    import torch

    keys = small_keys()
    assert len(params) == 155 and len(keys) == 26 and keys <= params.keys()
    assert sum(v.numel() for v in params.values()) == FULL
    assert sum(params[k].numel() for k in keys) == SMALL
    for k, v in params.items():
        assert v.dtype == (torch.float32 if k in keys else torch.bfloat16)
        assert k in keys or k.startswith("vlm_with_expert.lm_expert.")


def check_previous(fresh):
    previous.check_previous(fresh)
    assert read(fresh / "rl6/complete.json") == dict(
        strict_pairs=True,
        code=FLOW,
        stages=["B", "C", "D"],
        train_episodes=36864,
        archives=1152,
        evaluations=6000,
        reference=sha(fresh / "rl4/complete.json"),
        iterations=96,
    )
    parent = sha(fresh / "rl6/complete.json")
    assert read(fresh / "readouts1/predecessor.json") == dict(code=SFT, parent=parent, audit=True)
    report = read(fresh / "readouts1/complete.json")
    assert report == dict(
        strict_pairs=True,
        code=SFT,
        stages=["fit1000", "fit2000", "test1000", "test2000"],
        parent=parent,
        fits=8,
        updates=320000,
        evaluations=8000,
        checkpoints=64,
        blocks=800,
    )
    return sha(fresh / "readouts1/complete.json")


def make_spec(ref, code, cell):
    frozen, limit = options(cell)
    spec = previous.make_spec(ref, code, "B")
    assert spec["lr"] == 5e-7 and spec["trainable"] == FULL and spec["sigma"] == 0.05
    spec.update(
        cell=cell,
        base="B",
        freeze_body=frozen,
        replay_limit=limit,
        trainable=SMALL if frozen else FULL,
        demo_limit=50,
        optimizer_tensors=26 if frozen else 155,
    )
    return spec


def check_streams(stage, rows, ref):
    previous.check_streams("B", rows, ref)
    frozen, limit = options(stage)
    for r in rows:
        assert (
            r["factor"],
            r["replay_limit"],
            r["freeze_body"],
            r["optimizer_tensors"],
        ) == (stage, limit, frozen, 26 if frozen else 155)
        for e in r["epochs"]:
            assert (
                abs(
                    e["loss"]
                    - r["demo_mass"] * e["cfm_demo"]
                    - 0.25 * (e["cfm_current"] + e["cfm_replay"])
                )
                < 1e-6
            )


def verify_rows(fresh, stage, name, rows):
    ref = fresh / "rl3" / name
    check_streams(stage, rows, read(ref / "curve.json"))
    baseline = read(fresh / "rl6/B" / name / "curve.json")
    assert len(baseline) == 96
    pairs = [baseline]
    if stage != STAGES[0]:
        pairs.append(read(fresh / "rl7" / STAGES[0] / name / "curve.json"))
    for other in pairs:
        assert len(other) == 96
        for r, s in zip(rows, other):
            assert all(r[k] == s[k] for k in PAIR)
            if r["step"] == 1:
                assert all(r[k] == s[k] for k in FIRST)
    for row in rows:
        m, s = row["motion"], row["safety"]
        assert m["n"] == 32 and m["successes"] == s["converted"] and m["reach90"] == s["peak90"]
        assert (
            0 <= m["stall24"] <= m["opportunity"] <= m["reach90"] <= 32
            and 0 <= m["slip"] <= m["reach90"]
        )
        assert m["k2"] == m["k4"] == 0 and m["calls"] == row["active"]
        assert abs(m["peak"] - row["train"]["coverage"]) < 1e-8 and 0 <= row["credit_error"] < 0.001
    if rows:
        proof = read(fresh / "rl7" / stage / name / "first.json")
        orig = read(ref / "first.json")
        assert all(
            proof[k] == orig[k] for k in ("parent", "common_draws", "stream", "jitter", *FIRST)
        )


def audit_one(path, row, stage, spec):
    import numpy as np

    frozen, limit = options(stage)
    with np.load(path / f"round-{row['step']:05d}.credit.npz", allow_pickle=False) as ledger:
        assert (
            str(ledger["factor"]) == stage
            and int(ledger["replay_limit"]) == limit
            and bool(ledger["freeze_body"]) == frozen
        )
    return previous.audit_one(path, row, "B", spec)


def verify_stage(fresh, stage, code, *, final=False, deep=False):
    from checks import agree, verify_report

    assert stage in STAGES and (not deep or final)
    count = {"episodes": 0, "updates": 0, "max_error": 0.0}
    for name in NAMES:
        folder = fresh / "rl7" / stage / name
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
                    report,
                    folder,
                    spec,
                    j,
                    report["sha"],
                    1000 if tag == "eval" else 73000,
                    False,
                )
            count["episodes"] += 100
    if final:
        assert count["episodes"] == 2000 and count["updates"] == 384
    return count


ALL = (*STAGES, "vision")


def stage_receipt(code, stage, parent):
    assert stage in ALL
    return dict(
        stage=stage,
        code=code,
        strict_pairs=True,
        parent=parent,
        train_episodes=12288 if stage in STAGES else 0,
        episodes=2000,
        updates=384 if stage in STAGES else 80000,
    )


def full_receipt(code, parent):
    return dict(
        code=code,
        strict_pairs=True,
        stages=list(ALL),
        parent=parent,
        iterations=96,
        train_episodes=49152,
        archives=1536,
        evaluations=8000,
        vision_fits=2,
        vision_updates=80000,
        vision_evaluations=2000,
    )
