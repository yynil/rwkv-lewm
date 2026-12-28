"""Protocol constants and pure, held-out selection. No test results enter ranking."""

import hashlib, json, os
from pathlib import Path

SEEDS = (1000, 2000, 3000, 4000)
ARMS = "ABCDEF"
SCREEN = list(range(82000, 82100))
TEST = list(range(1000, 1100))
RUN = Path("runs")
STEPS = 20000
ITERS = 96


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


V2 = {
    "learn": "c25400b52054b570ae7da325faed4828a251f134605189d4bf0829b1edfcc27d",
    "policy": "e4e65325bd759cb98e3badf17ae4ae504e33a6128b0fa1e2c0ee4edc2ffd27c7",
    "features": "d5a8d9338560dd0fc35391373842c405606e776f9cd630c1cd4d45c62a06116d",
    "vision": "069812175901de2084a792bf269355282d6d2496be8727d503e88320a94a650f",
    "simulator": "7143cbf73ff1be79ed6ab033e722373c605205a93d4f075a8b669721aba625bf",
    "common": "39775f5865c0719729d8ce7f02488a38694997e92cec28088944833e7fadccfd",
}


def code():
    assert all(sha(Path(os.environ["V2_CODE"]) / (k + ".py")) == v for k, v in V2.items())
    return {
        k: sha(Path("code") / (k + ".py"))
        for k in ("protocol", "v3model", "direct", "train_v3", "verify_v3", "dispatch")
    }


def put(p, r):
    tmp = p.with_suffix(".part")
    with tmp.open("w") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)


def cases(p, ids):
    d = read(p)
    rows = d["rows"]
    assert [i["seed"] for i in rows] == ids
    assert all(0 < r["steps"] <= 300 and r["success"] == (r["coverage"] > 0.95) for r in rows)
    assert d["summary"]["hits"] == sum(r["success"] for r in rows)
    assert d["summary"]["n"] == len(ids)
    return d["summary"]["hits"]


def select(root):
    scores = {a: [cases(root / a / str(s) / "screen.json", SCREEN) for s in SEEDS] for a in ARMS}
    return dict(
        hits=scores,
        selected=sorted(ARMS, key=lambda a: (-sum(scores[a]), a))[:2],
        rule="sum of four screen hits, tie by arm letter",
    )
