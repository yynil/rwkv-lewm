"""Independent, CPU-only audit. Reads curve receipts and credit sidecars, never imports the learner.
Usage: python -B ledger_check.py /path/to/fresh [--receipts /alternate/fresh]
"""

from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np
import hashlib


def read(p):
    return json.loads(p.read_bytes(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def weights(wins, arm):
    raw = np.array(
        [
            int(ok)
            * (
                1
                if arm == "B"
                else sum(not other for other in wins[4 * (i // 4) : 4 * (i // 4 + 1)])
            )
            for i, ok in enumerate(wins)
        ]
    )
    return raw / max(1, int(raw.sum()))


def target_share(lengths, episode_weights, stride):
    """Fraction of the loss weight on positions 9..50 within each replay window."""
    start = np.arange(0, 300, stride)[:, None]
    length = np.clip(lengths[None] - start, 0, 50)
    suffix = np.maximum(length - 8, 0) / np.maximum(1, length)
    by_episode = suffix.sum(0) / (length > 0).sum(0)
    return float(by_episode @ episode_weights)


def check(path, row):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["credit_sha"]
    with np.load(path, allow_pickle=False) as f:
        assert str(f["trajectory_sha"]) == row["trajectory_sha"]
        return {
            k: f[k]
            for k in f.files
            if k not in ("components", "progress", "settlement", "success_event")
        }


def main(base, receipts=None):
    meta = receipts or base
    stats = {s: Counter() for s in "BCD"}
    ms, ma, mt = 0.0, 0.0, 0.0
    if not __debug__:
        raise RuntimeError("Enable Python assertions before auditing")
    mass = {stage: [] for stage in "BC"}
    for stream in ("D-1000", "Drep-1000", "D-2000", "Drep-2000"):
        seed = int(stream.split("-")[1])
        prev = read(base / "rl3" / stream / "curve.json")
        series = {s: read(meta / "rl6" / s / stream / "curve.json") for s in "BCD"}
        assert len(prev) == 96 and all(len(x) == 96 for x in series.values())
        for j, prior in enumerate(prev, 1):
            fname = f"round-{j:05d}.credit.npz"
            old = check(base / "rl3/training" / stream / fname, prior)
            demo = None
            for arm, rows in series.items():
                row = rows[j - 1]
                assert row["step"] == j
                assert all(row[k] == prior[k] for k in ("common_draws", "jitter", "stream"))
                if j == 1:
                    assert all(
                        row[k] == prior[k]
                        for k in ("sample", "normalized", "commands", "decisions", "rewards")
                    )
                cr = check(base / "rl6" / arm / "training" / stream / fname, row)
                assert str(cr["cell"]) == arm
                st = stats[arm]
                c, b, phi, r = [cr[k] for k in ("count", "binary", "baseline", "reward")]
                assert b.shape == c.shape == phi.shape == r.shape and c.shape[1] == 32
                n = c.sum(0)
                valid = c > 0
                assert ((n > 0) & (n <= 300)).all()
                ix = 8 * np.arange(len(c))[:, None]
                np.testing.assert_array_equal(c, np.clip(n - ix, 0, 8))
                assert np.isin(b, [0, 1]).all() and (b.sum(0) <= 1).all()
                assert np.all(b[ix + c != n] == 0) and np.all(b[~valid] == 0)
                hits = b.sum(0).astype(bool)
                assert hits.sum() == row["train"]["successes"] and np.all(n[~hits] == 300)
                assert np.all(phi[~valid] == 0) and np.all(r[~valid] == 0)
                np.testing.assert_allclose(
                    r, b + np.diff(phi, axis=0, append=np.zeros((1, 32))), atol=3e-12, rtol=0
                )
                ms = max(ms, float(np.max(abs(r.sum(0) + phi[0] - hits))))
                assert np.array_equal(r.sum(0) > 0, hits)
                assert int(valid.sum()) == row["active"]
                st.update(batches=1, episodes=32, decisions=int(valid.sum()), wins=int(hits.sum()))
                if arm != "D":
                    assert str(cr["archive_sha"]) == row["archive_sha"] == prior["trajectory_sha"]
                    hist = old["binary"].sum(0).astype(bool)
                    a, h = weights(hits, arm), weights(hist, arm)
                    for w, key in [(a, "win_weight"), (h, "archive_weight")]:
                        np.testing.assert_allclose(cr[key], w, atol=1e-12, rtol=0)
                    assert (
                        np.count_nonzero(a) == row["positive"]
                        and np.count_nonzero(h) == row["historical"]
                    )
                    assert np.isclose(row["demo_mass"] + 0.25 * (a.sum() + h.sum()), 1)
                    ids = cr["demo_ids"]
                    assert (
                        ids.shape == (2, 16, 32)
                        and ids.min() >= 0
                        and ids.max() < 25650
                        and np.unique(ids).size == ids.size
                    )
                    assert hashlib.sha256(ids.tobytes()).hexdigest() == row["demo_sha"]
                    expected = np.random.default_rng(18_000_000 + 1000 * seed + j).choice(
                        25650, (2, 16, 32), replace=False
                    )
                    np.testing.assert_array_equal(ids, expected)
                    mass[arm].append(
                        [
                            target_share(n, a, 8),
                            target_share(old["count"].sum(0), h, 40),
                            float(a.sum() + h.sum()),
                        ]
                    )
                    if demo is not None:
                        np.testing.assert_array_equal(demo, ids)
                        assert row["cfm_draw_sha"] == series["B"][j - 1]["cfm_draw_sha"]
                    demo = ids
                    for rec in row["epochs"]:
                        assert (
                            abs(
                                rec["loss"]
                                - row["demo_mass"] * rec["cfm_demo"]
                                - 0.25 * (rec["cfm_current"] + rec["cfm_replay"])
                            )
                            < 1e-6
                        )
                    st.update(online=int((a > 0).sum()), replay=int((h > 0).sum()))
                    continue
                # Closed-form discounted sums of binary TD residuals, no recursive GAE call.
                P = cr["pre_update"].astype("float64") * valid
                delta = b + np.diff(P, axis=0, append=np.zeros((1, 32)))
                dt = np.arange(len(c))[None, :] - np.arange(len(c))[:, None]
                raw = np.triu(0.95**dt) @ delta
                norm = (raw - raw[valid].mean()) / max(raw[valid].std(), 1e-5)
                ma = max(ma, float(abs(norm * valid - cr["advantage"]).max()))
                mt = max(mt, float(abs((raw + P - phi - cr["value_target"])[valid]).max()))
                # Eligibility excludes terminals. Zero advantage is never counted as a boost.
                nonterminal = np.roll(valid, -1, axis=0)
                nonterminal[-1] = False
                st.update(
                    agreement=int(((norm > 0) == hits)[valid].sum()),
                    opposite=int(((r * norm < 0) & (abs(r) > 0.001) & nonterminal).sum()),
                    dense=int(((abs(r) > 0.001) & nonterminal).sum()),
                )
                assert row["epochs"][0]["max_abs_log"] < 1.0e-4

    assert ms < 3e-12 and ma < 1.0e-5 and mt < 1.0e-5
    assert all(s["batches"] == 384 and s["episodes"] == 12288 for s in stats.values())
    summary = {}
    for arm, data in mass.items():
        assert len(data) == 384
        current, history, available = np.asarray(data).sum(axis=0)
        summary[arm] = dict(
            replay_suffix_fraction=(current + history) / available,
            full_objective_fraction=0.25 * (current + history) / len(data),
        )
    return dict(
        stats=stats,
        target_mass=summary,
        max_terminal_error=ms,
        max_gae_error=ma,
        max_target_error=mt,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--receipts", type=Path)
    print(json.dumps(main(**vars(p.parse_args())), indent=2))
