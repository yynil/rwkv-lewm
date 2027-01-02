"""Local invariance and input boundary checks, independent of validation scores."""

from pathlib import Path
import argparse
import numpy as np
from bank import examples, PAST
from online import prepare
from probes import questions, CONTACT, NORMAL
from controller import effects


def check(root):
    with np.load(next(root.glob("*.npz")), allow_pickle=False) as row:
        assert row["lengths"][0] > 12
        s = row["state"][:13, :5].copy()
        a = row["action"][:12].astype(float)
    rows = np.array([6])
    x, cmd, truth = examples(s, a, rows)
    disturbed = s.copy()
    disturbed[7:, :] += 100
    x2, u2, y2 = examples(disturbed, a, rows)
    assert (
        np.array_equal(x, x2)
        and np.array_equal(cmd, u2)
        and not np.array_equal(truth, y2)
    )
    angle = 0.77
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )

    def move(z):
        return z @ rotation + np.array([97.0, 31.0])

    alt = s.copy()
    alt[:, :2] = move(s[:, :2])
    alt[:, 2] += angle
    alt[:, 3:] = move(s[:, 3:])
    for before, after in zip([x, cmd, truth], examples(alt, move(a), rows)):
        np.testing.assert_allclose(before, after, atol=1e-9)
    hist = []
    for j in range(6 - PAST, 7):
        u = np.exp(1j * s[j, 2])
        c = complex(*s[j, :2]) + 45j * u
        hist.append((c, u, complex(*s[j, 3:]), complex(*a[j])))
    online, act, _, _ = prepare([hist], np.array([3]))
    np.testing.assert_allclose(online[:1], x, atol=1e-10)
    np.testing.assert_allclose(act[:1, :PAST], cmd[:, :PAST], atol=1e-10)
    xx, aa = questions()
    assert len(xx) == len(CONTACT) * 3
    for k in range(len(CONTACT)):
        base = 256 + 256j + CONTACT[k]
        obs = np.tile(np.array([256, 211, 0, base.real, base.imag]), (8, 1))
        cmd = np.array(
            [[base.real, base.imag]] * PAST
            + [[z.real, z.imag] for z in [base + 12 * NORMAL[k]] * 4]
        )
        xb, ub, _ = examples(obs, cmd, np.array([PAST]))
        np.testing.assert_allclose(xb[0], xx[3 * k], atol=1e-6)
        np.testing.assert_allclose(ub[0], aa[3 * k], atol=1e-6)
    v = np.ones((76, 3, 4, 3))
    assert (effects(v, "no_yaw")[0][:, 2] == 0).all()
    assert "LEVER" not in Path(__file__).with_name("controller.py").read_text()
    print(
        "Passed future-state exclusion, SE(2) invariance, history alignment, 76 probe round trips and yaw masking."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    check(p.parse_args().archive)
