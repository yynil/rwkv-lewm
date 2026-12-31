"""Fit a frozen readout on opposite-seed exploratory ledgers only. No test or target fit labels."""

import hashlib
import json
import sys
from pathlib import Path


def design(phi, remaining):
    import numpy as np

    u = (phi - 0.25) * 5
    tau = remaining / 300.0
    logt = np.log(tau)
    return np.stack([np.ones_like(u), u, u**2, logt, tau, logt * u, tau * u], axis=-1)


def sources(root, target):
    assert target in (1000, 2000)
    other = 3000 - target
    pairs = []
    for method in ("D", "Drep"):
        name = f"{method}-{other}"
        rows = json.loads((root / name / "curve.json").read_bytes())
        spec = json.loads((root / name / "spec.json").read_bytes())
        assert spec["seed"] == other and spec["method"] == method and spec["gae_lambda"] == 0.95
        for j in range(1, 25):
            r = rows[j - 1]
            assert r["step"] == j
            pairs.append((name, j, r["credit_sha"], r["trajectory_sha"]))
    return pairs


def provenance(pairs):
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def data(root, target):
    import numpy as np

    pairs = sources(root, target)
    xx, yy = [], []
    for name, j, digest, archive in pairs:
        f = root / "training" / name / f"round-{j:05}.credit.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digest
        with np.load(f, allow_pickle=False) as c:
            assert str(c["trajectory_sha"]) == archive
            count = c["count"]
            ok = count > 0
            assert count.shape[1] == 32 and ok[0].all() and not (ok[1:] & ~ok[:-1]).any()
            y = c["binary"].sum(0)
            assert np.isin(y, [0, 1]).all()
            left = 300 - count.cumsum(0) + count
            xx.append(design(c["baseline"][ok], left[ok]))
            yy.append(np.broadcast_to(y, count.shape)[ok])
    return np.concatenate(xx), np.concatenate(yy), provenance(pairs)


def fit(root, target):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit

    x, y, src = data(root, target)

    def objective(w):
        z = x @ w
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * w[1:] @ w[1:], x.T @ (expit(z) - y) + np.r_[
            0.0, w[1:]
        ]

    sol = minimize(
        objective, np.zeros(7), method="L-BFGS-B", jac=True, options={"ftol": 1e-12, "maxiter": 400}
    )
    assert sol.success and np.isfinite(sol.x).all()
    return {
        "source_seed": 3000 - target,
        "source": src,
        "rounds": [1, 24],
        "episodes": 1536,
        "decisions": len(y),
        "coeff": sol.x.tolist(),
    }


if __name__ == "__main__":
    out = {str(t): fit(Path(sys.argv[1]), t) for t in (1000, 2000)}
    print(json.dumps(out, indent=2, allow_nan=False))
