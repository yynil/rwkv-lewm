"""Check all final evaluation receipts before promoting the next experiment."""
import hashlib
import json
from pathlib import Path

SEEDS = (1000, 2000, 3000, 4000)
CONDITIONS = ("clean", "dark", "shadow", "noise")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_test(result):
    rows, summary = result["rows"], result["summary"]
    assert [r["seed"] for r in rows] == list(range(1000, 1100))
    assert all(type(r["success"]) is bool and 1 <= r["steps"] <= 300
               and r["success"] == (r["coverage"] > .95)
               and (r["success"] or r["steps"] == 300) for r in rows)
    hits = sum(r["success"] for r in rows)
    assert summary["n"] == 100 and summary["hits"] == hits and summary["rate"] == hits / 100
    return hits


def ready(folder, weights=True):
    assert __debug__
    if not all((folder / str(s) / "complete.json").is_file() for s in SEEDS):
        return False
    for s in SEEDS:
        d = folder / str(s)
        final = read(d / "complete.json")
        world = read(d / "world-done.json")
        cfg = world["config"]
        assert cfg["seed"] == final["seed"] == s and cfg["layout"] == "FFFFFFFF"
        assert cfg["mode"] == "Full" and final["world"] == world["cal"]
        assert world["steps"] == 264 and final["steps"] == 20000 and final["iters"] == 96
        for name, n in (("world", 264), ("sft", 20000), ("rl", 96)):
            record = read(d / (name + ".json"))
            assert record["step"] == n and record["spec"]["seed"] == s
            if name == "world":
                assert record["spec"] == cfg and len(record["rows"]) == n
            else:
                assert record["spec"]["world"] == world["cal"]
        for epoch in range(1, 11):
            for bn in ("raw", "cal"):
                val = read(d / f"val-{epoch:02}-{bn}.json")
                assert (val["epoch"], val["bn"], val["n"]) == (epoch, bn, 56832)
        for stage in ("sft", "rl"):
            for c in CONDITIONS:
                check_test(read(d / f"test-{stage}-{c}.json"))
        if weights:
            for name, key in (("cal-10", "world"), ("sft-final", "parent"), ("rl-final", "final")):
                assert digest(d / (name + ".pt")) == final[key]
    return True


if __name__ == "__main__":
    print("complete" if ready(Path("runs")) else "pending")
