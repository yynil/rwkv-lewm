"""Exercise the queue, pairing, tamper detection and selection in a temporary tree."""

import tempfile
from pathlib import Path
from unittest.mock import patch
import dispatch as q
from protocol import ARMS, SEEDS, SCREEN, TEST, code, put, sha, read


def panel(path, seeds, k):
    put(
        path,
        dict(
            summary=dict(hits=k, n=100),
            rows=[
                dict(seed=s, success=i < k, steps=1, coverage=float(i < k))
                for i, s in enumerate(seeds)
            ],
        ),
    )


def check(root):
    with patch.object(q, "LENGTH", root), patch.object(q, "query", side_effect=AssertionError):
        assert q.DEVICES == (0, 1, 2)
        assert not q.idle(0)
        put(root / "complete.json", dict(cap=16, steps=1170, epochs=10))
        put(root / "progress.json", dict(step=1169))
        assert not q.idle(1)
        put(root / "progress.json", dict(step=1170))
        assert q.released()
        try:
            q.idle(3)
        except AssertionError:
            pass
        else:
            raise AssertionError("GPU3 not excluded")
        (root / "complete.json").unlink()
    assert not (root / "selection.json").exists()
    for a in ARMS:
        for s in SEEDS:
            d = root / a / str(s)
            d.mkdir(parents=True)
            for tag in ("last", "final"):
                (d / f"sft-{tag}.pt").write_bytes(b"mock")
            panel(d / "screen.json", SCREEN, ord(a) - 64)
            panel(d / "test-sft.json", TEST, 80 - ord(a))
            put(
                d / "sft.json",
                dict(
                    spec=dict(arm=a, seed=s, code=code()),
                    step=20000,
                    rows=[
                        dict(step=i, ids=i, random=s, initial=s)
                        for i in [1, 100, *range(500, 20001, 500)]
                    ],
                ),
            )
            put(
                d / "sft-done.json",
                dict(
                    steps=20000,
                    parent=sha(d / "sft-final.pt"),
                    hits=80 - ord(a),
                    screen=ord(a) - 64,
                ),
            )
    bad = root / "F/4000/sft.json"
    log = read(bad)
    log["rows"][-1]["random"] = 1234
    put(bad, log)
    try:
        q.validate_sft(root)
    except AssertionError:
        pass
    else:
        raise AssertionError("Unpaired rows accepted")
    assert not (root / "selection.json").exists()
    log["rows"][-1]["random"] = 4000
    put(bad, log)
    assert q.validate_sft(root) == ["F", "E"]
    assert q.validate_sft(root) == ["F", "E"]
    with patch.object(q, "RUN", root):
        assert not q.pending("sft", ARMS)
        assert len(q.pending("rl", "FE")) == 8
        for _, a, s in q.pending("rl", "FE"):
            d = root / a / str(s)
            for tag in ("last", "final"):
                (d / f"rl-{tag}.pt").write_bytes(b"mock")
            panel(d / "test-rl.json", TEST, 20)
            parent = sha(d / "sft-final.pt")
            put(
                d / "rl.json",
                dict(
                    spec=dict(parent=parent, selection=sha(root / "selection.json")),
                    step=96,
                    rows=[dict(total=32)],
                ),
            )
            put(
                d / "rl-done.json",
                dict(parent=parent, iters=96, hits=20, total=32, final=sha(d / "rl-final.pt")),
            )
        q.finish(["F", "E"])
        assert read(root / "complete.json")["interactions"] == 8 * 32


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
    print("Queue and selection checks passed")
