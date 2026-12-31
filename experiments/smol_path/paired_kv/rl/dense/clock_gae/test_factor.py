"""CPU checks for the live estimator, exact thresholding, scope, padding and ledger integrity."""

from types import SimpleNamespace

import numpy as np
import rl_policy as rl
import torch
from credit_update import inject, prepare
from factorial import CELLS, calibration_stats, fixed_prior, flags, fold, verify_credit
from reward import Scale, score


class Toy(torch.nn.Module):
    def forward(self, v, w, p, remaining):
        return remaining.squeeze(-1) * 0.08 - 0.02


def fixture():
    seq = []
    for i in range(32):
        n = [300, 1, 17, 264][i % 4]
        s = np.zeros((n + 1, 14), dtype=float)
        s[:, 5:7] = [200, 200]
        s[:, 8] = np.resize(np.repeat([0.8999999999, 0.9, 0.91, 0.7], 8), n + 1)
        if n < 300:
            s[n, 8] = 0.951
        seq.append(s)
    trace = {"state": np.vstack(seq), "lengths": np.array([len(s) - 1 for s in seq])}
    trace["hit"] = trace["lengths"] < 300
    shaped = score(trace, Scale(118.0, 114.0, 1.12, 0.87))
    trace.update(count=shaped["count"], binary=shaped["binary"])
    batch = {
        "v": None,
        "w": None,
        "p": None,
        "count": torch.from_numpy(trace["count"]),
        "reward": torch.from_numpy(trace["binary"]).float(),
    }
    return trace, shaped, batch


def fixture_test():
    trace, shaped, batch = fixture()
    original = rl.gae
    for seed in (1000, 2000):
        learner = SimpleNamespace(value=Toy(), seed=seed)
        results = {}
        for cell in CELLS:
            clock, adaptive = flags(cell)
            prior, p, out, fields, err = prepare(learner, batch, trace, shaped, cell)
            online = {k: v for k, v in trace.items() if k not in ("count", "binary")}
            check = prepare(learner, batch, online, shaped, cell)
            assert torch.equal(check[2].normalized, out.normalized)
            assert err < 1e-5
            assert fields["start_coverage"][0, 0] < 0.90 and fields["start_coverage"][1, 0] == 0.9
            np.testing.assert_allclose(
                fields["lam"][:4, 0],
                [0.95, 0.5 if adaptive else 0.95, 0.5 if adaptive else 0.95, 0.95],
            )
            assert fields["lam"][1:, 1].sum() == 0 and out.terminal_weight[0, 1] == 1
            assert torch.isfinite(out.normalized).all()
            active = batch["count"] > 0
            budget = rl.remaining_budget(batch["count"])
            with inject(learner, batch, prior, p, out):
                actual = learner.value(None, None, None, budget)
                a, tgt = rl.gae(batch["reward"], actual, active)
                assert torch.equal(a, out.normalized)
                for t in range(len(p)):
                    part = learner.value(None, None, None, budget[t])
                    torch.testing.assert_close(part[active[t]], actual[t][active[t]])
                if cell == "g95":
                    base = original(batch["reward"], actual, active)
                    assert torch.equal(a, base[0]) and torch.equal(tgt, base[1])
            assert not learner.value._forward_hooks and rl.gae is original
            try:
                with inject(learner, batch, prior, p, out):
                    raise LookupError("controlled interruption")
            except LookupError:
                pass
            assert not learner.value._forward_hooks and rl.gae is original
            results[cell] = fields
            for key in (
                "advantage",
                "pre_update",
                "value_target",
                "lam",
                "start_coverage",
                "residual_target",
                "prior",
            ):
                bad = {**shaped, **fields, key: fields[key].copy()}
                bad[key][0, 0] += 0.1
                try:
                    verify_credit(bad, fields["start_coverage"], cell, seed)
                except AssertionError:
                    pass
                else:
                    raise AssertionError(f"Undetected edit to {key}")
            assert calibration_stats({**shaped, **fields})["near"]["n"] > 0
            if clock:
                phi = np.full((38, 32), 0.45)
                counts = np.full_like(phi, 8, dtype=int)
                counts[-1] = 4
                prior = fixed_prior(phi, counts, fold(seed)["coeff"])
                assert prior[12, 0] > prior[36, 0]
        for key in ("pre_update", "prior"):
            np.testing.assert_array_equal(results["g95"][key], results["local"][key])
            np.testing.assert_array_equal(results["clock"][key], results["joint"][key])
        for key in ("lam", "start_coverage"):
            np.testing.assert_array_equal(results["clock"][key], results["g95"][key])
            np.testing.assert_array_equal(results["joint"][key], results["local"][key])
        assert len({x["advantage"].tobytes() for x in results.values()}) == 4
    print(
        "CPU schedule, countdown, archive corruption and failure cleanup checks passed", flush=True
    )


def test_factor():
    fixture_test()


if __name__ == "__main__":
    fixture_test()
