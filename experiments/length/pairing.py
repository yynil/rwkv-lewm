"""Verify all architecture runs saw the same ordered transitions and optimizer settings."""

import hashlib
import json


def check_config(whole, candidate, cap):
    assert whole["history"] == "whole episode"
    assert candidate["history"] == candidate["reset_every"] == cap
    for key in whole.keys() - {"history", "code"}:
        assert candidate[key] == whole[key], (cap, key)
    native = "../stateful_cuda/build/x070.so"
    assert candidate["code"].keys() == whole["code"].keys()
    for key in whole["code"]:
        if key != native or "4090" not in candidate["gpu"]:
            assert candidate["code"][key] == whole["code"][key], (cap, key)


def batches(path):
    ordered = hashlib.sha256()
    with path.open() as f:
        for epoch in range(1, 11):
            ids = set()
            transitions = 0
            for batch in range(1, 118):
                row = json.loads(next(f))
                assert row["step"] == 117 * (epoch - 1) + batch
                assert row["epoch"] == epoch and row["batch"] == batch
                assert set(row["arms"]) == {"RWKV", "Full", "Hybrid"}
                assert len(row["episodes"]) == (128 if batch < 117 else 100)
                ids.update(row["episodes"])
                transitions += row["transitions"]
                keys = ("episodes", "counts", "frames", "transitions")
                ordered.update(json.dumps([row[k] for k in keys]).encode())
            assert len(ids) == 14948 and transitions == 364610
        assert next(f, None) is None
    return ordered.hexdigest()


def verify(whole, root):
    def read(p):
        return json.loads(p.read_text())

    cfg = read(whole / "config.json")
    signature = batches(whole / "train.jsonl")
    lengths = []
    for cap in (8, 16):
        path = root / f"cap{cap}"
        config = read(path / "config.json")
        check_config(cfg, config, cap)
        assert signature == batches(path / "train.jsonl")
        assert config["length_code"] == read(path / "complete.json")["code"]
        lengths.append(config)
    assert lengths[0]["length_code"] == lengths[1]["length_code"]
    return dict(order_sha256=signature, steps=1170, devices=[c["gpu"] for c in lengths])
