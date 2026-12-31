"""Predeclared comparisons and fail-closed tests for archived trial evidence."""

import hashlib
import json
from pathlib import Path

JOBS = tuple((m, s) for s in (1000, 2000) for m in ("D", "Drep"))
NAMES = [f"{m}-{s}" for m, s in JOBS]
TESTS = [("eval", j) for j in (24, 48, 72, 96)] + [("new", 96)]
LAM = {"g95": 0.95, "g80": 0.8, "g50": 0.5}
STAGES = ("cadence", "g80", "g50")
SOURCES = ("g95", "adaptive", "g80", "g50")


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_ref(done):
    if not (
        done.get("strict_pairs") is True
        and done.get("iterations") == 96
        and done.get("episodes") == 2000
        and done.get("archives") == 384
        and done.get("train_episodes") == 12288
        and sorted(done.get("completed", [])) == sorted(NAMES)
    ):
        raise ValueError("Predecessor not verified")


def spec_for(ref, code, stage):
    assert stage in ("g80", "g50") and ref["gae_lambda"] == 0.95
    assert ref["reward"] == "sft_potential_v2" and ref["gamma"] == 1 and ref["interval"] == 8
    assert ref["iterations"] == 96 and ref["batch"] == 32 and ref["parent_step"] == 40000
    assert ref["plan"] == 50 and ref["horizon"] == 300 and ref["passes"] == 2
    return dict(ref, code=code, gae_lambda=LAM[stage], paired_code=ref["code"])


def select_lambda(rl, stage):
    # A process owns exactly one fit. Both learner.train and update.credit resolve rl_policy.gae.
    if stage not in LAM or rl.GAE_LAMBDA != 0.95:
        raise ValueError("Refuse reconfiguration in an active process")
    rl.GAE_LAMBDA = LAM[stage]
    assert rl.gae.__globals__["GAE_LAMBDA"] == LAM[stage]
    assert rl.Learner.train.__globals__["gae"] is rl.gae


def check_pairs(rows, ref):
    assert len(rows) <= 96 and len(ref) == 96
    for i, (x, y) in enumerate(zip(rows, ref)):
        assert x["step"] == y["step"] == i + 1
        keys = ["stream", "common_draws", "jitter"]
        if i == 0:
            keys += ["commands", "decisions", "normalized", "sample", "rewards"]
        assert all(x[k] == y[k] for k in keys)
        s = x["safety"]
        assert (
            x["train"]["n"] == 32 and x["train"]["successes"] == s["converted"] <= s["peak90"] <= 32
        )
        assert x["train"]["rate"] == x["mean_return"] == x["train"]["successes"] / 32
        assert len(x["epochs"]) == 2 and x["active"] == 32 + s["nonterminal"]
        assert x["epochs"][0]["max_abs_log"] < 1e-4
        assert not (s["bad_pose"] or s["false_win"]) and s["max_imbalance"] <= 2e-12
        assert json.dumps(x, allow_nan=False)


def verify_credit(a, lam):
    """Independent CPU recurrence using archived pre-update values and dense rewards."""
    import numpy as np

    mask = a["count"] > 0
    v = a["pre_update"].astype(np.float64) - a["baseline"]
    r = a["reward"].astype(np.float64)
    assert r.shape == v.shape == mask.shape and r.shape[1] == 32
    adv = np.zeros_like(v)
    tail = nxt = np.zeros(v.shape[1])
    for i in reversed(range(len(v))):
        tail = (r[i] + nxt - v[i] + lam * tail) * mask[i]
        adv[i] = tail
        nxt = v[i] * mask[i]
    sel = adv[mask]
    norm = (adv - sel.mean()) / max(1e-5, sel.std()) * mask
    assert np.isfinite(norm).all()
    np.testing.assert_allclose(norm, a["advantage"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose((adv + v)[mask], a["value_target"][mask], atol=1e-5, rtol=1e-5)
    return float(np.max(np.abs(norm - a["advantage"])))


def audit_training(root, name, rows, lam):
    import numpy as np

    path = root / "training" / name
    assert len(list(path.glob("round-*.npz"))) == 2 * len(rows)
    max_err = 0.0
    for row in rows:
        f = path / f"round-{row['step']:05}.npz"
        p = f.with_suffix(".credit.npz")
        assert sha(f) == row["trajectory_sha"] and sha(p) == row["credit_sha"]
        with np.load(p) as credit:
            assert str(credit["trajectory_sha"]) == row["trajectory_sha"]
            max_err = max(max_err, verify_credit(credit, lam))
    return max_err
