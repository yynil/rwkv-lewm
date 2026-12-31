"""CPU-only tests for training labels, arbitrary episode boundaries and FPO++ ratios."""


def check():
    import torch
    import numpy as np
    from improve import draw_objective, rl, per_draw
    from replay import weights, windows, demo_ids, evidence

    wins = np.array([1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0] + [0] * 16)
    b, c = [weights(s, wins) for s in "BC"]
    assert np.allclose(b, wins / 10) and np.allclose(c[:4], 0)
    assert np.allclose([c[12], c[8], c.sum()], [3 * c[4], 2 * c[4], 1])
    assert not np.any(c[wins == 0]) and not weights("C", np.ones(32)).any()
    assert evidence("C", 1000, 1, np.zeros(32), np.ones(32), "x")[1]["demo_mass"] == 1
    assert evidence("B", 1000, 1, wins, np.ones(32), "x")[1]["demo_mass"] == 0.5
    assert np.array_equal(demo_ids(1000, 1), demo_ids(1000, 1))
    assert not np.array_equal(demo_ids(1000, 1), demo_ids(1000, 2))
    assert not np.array_equal(demo_ids(1000, 1), demo_ids(2000, 1))
    a = torch.randn(32, 304, 2)
    lens = torch.tensor([1, 8, 9, 41, 49, 50, 298, 300] * 4)
    alt = a.clone()
    alt[torch.arange(304)[None] >= lens[:, None]] = float("nan")
    for t in range(0, 300, 8):
        val, mask = windows(alt, lens, t)
        assert torch.isfinite(val).all()
        assert torch.equal(mask.sum(1), (lens - t).clamp(0, 50))
        for i in range(32):
            assert torch.equal(val[i, mask[i]], a[i, t : min(t + 50, int(lens[i]))])
    adv = torch.tensor([1.0, -1.0, 0.75])
    valid = torch.tensor([True, True, False])
    x = torch.zeros(3, 4, requires_grad=True)
    left, stats = draw_objective(rl.objective, x, adv, valid)
    right, _ = rl.objective(x.mean(1), adv, valid)
    assert left == right and stats[0] == 2
    grad = lambda s: torch.autograd.grad(s, x)[0]
    torch.testing.assert_close(grad(left), grad(right))
    x = torch.tensor([[0.5, -0.5, 0, 0]] * 3, requires_grad=True)
    l, s = draw_objective(rl.objective, x, adv, valid)
    r, _ = rl.objective(x.mean(1), adv, valid)
    assert l != r and float(s[1]) == 1
    g = grad(l)
    assert g[0, 0] == 0 and g[0, 1] < 0 and g[1, 0] > 0 and g[1, 1] == 0 and not g[2].any()
    before = (rl.flow_score, rl.objective)
    try:
        with per_draw():
            assert before[0] != rl.flow_score
            raise ArithmeticError
    except ArithmeticError:
        assert (rl.flow_score, rl.objective) == before


def test_rules():
    check()


if __name__ == "__main__":
    check()
    print("All flow checks passed")
