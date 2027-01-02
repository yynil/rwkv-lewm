"""Collect complete seed-matched panels. No images or individual rollouts in the report."""

import argparse
from pathlib import Path
import json
from bank import sha, atomic_json


def read(f):
    return json.loads(f.read_text())


def main(root, mv):
    hashes = {
        k: sha(p / "last.pt")
        for k, p in [
            ("wide", mv / "wide"),
            ("clean", root / "clean"),
            ("mix", root / "mix"),
        ]
    }
    d = dict(
        models=hashes,
        audits={},
        training={},
        closed={},
        matched={},
        forecasts={},
        turns={},
        visibility={},
    )
    for k, run, panel, suffix in [
        ("clean", "data", "clean", ""),
        ("mix", "balanced", "balanced", "_mix"),
    ]:
        audit = read(root / run / "accepted.json")
        assert audit["base"] == hashes["wide"]
        for t in ("contact", "replay"):
            r = audit[t]
            assert r["kept"] + r["rejected"] == r["raw"]
        d["audits"][k] = audit
        epochs = read(root / k / "epochs.json")
        assert epochs[-1]["epoch"] == 4
        d["training"][k] = epochs
        f = read(root / ("physics" + suffix + ".json"))
        t = read(root / ("turns_mix.json" if suffix else "twins.json"))
        assert hashes[k] == t["model"] == f["model"]
        d["turns"][k] = t["probe"]
        d["forecasts"][k] = f
    d["forecasts"]["wide"] = read(mv / "wide/pair_metrics.json")
    assert d["forecasts"]["wide"]["model"] == hashes["wide"]

    def panel(name, first, n, tests):
        rows = {}
        misses = {}
        for key, path in tests.items():
            z = read(path)
            assert z["n"] == n and z["first"] == first
            if key != "rules":
                assert hashes[key] == z["model"]
                ids = [r["seed"] for r in z.pop("failures")]
                assert len(ids) == len(set(ids)) and all(
                    first <= i < first + n for i in ids
                )
                assert n - len(ids) == z["success"]
                misses[key] = set(ids)
            rows[key] = z
        d["closed"][name] = rows
        d["matched"][name] = {}
        for i, a in enumerate(misses):
            for b in list(misses)[i + 1 :]:
                ma, mb = misses[a], misses[b]
                d["matched"][name][a + "_to_" + b] = dict(
                    gained=len(ma - mb),
                    lost=len(mb - ma),
                    both_failed=len(ma & mb),
                    both_pass=n - len(ma | mb),
                )
        print(name, {k: v["success"] for k, v in rows.items()})

    c = root / "tests"
    p = mv / "tests"
    for kind in ["moving_two", "unseen_two", "mix_two"]:
        file = kind + ".json"
        panel(
            kind,
            51000000,
            500,
            dict(
                wide=p / "fresh-wide" / file,
                clean=c / "prior" / file,
                mix=c / "mixed" / file,
            ),
        )
    paths = {
        model: c / key / "orbit_two.json"
        for model, key in [("wide", "base"), ("clean", "clean"), ("mix", "balanced")]
    }
    panel("orbit_two", 52000000, 500, paths)
    for k, f in paths.items():
        stats = read(f.with_name("optical_check.json"))
        assert stats["n"] == 500 and stats["first"] == 52000000
        d["visibility"][k] = stats
    panel(
        "native",
        51000000,
        500,
        dict(
            rules=p / "new-rules.json",
            wide=p / "wide-native/stock.json",
            clean=c / "native/stock.json",
            mix=c / "balanced-native/stock.json",
        ),
    )
    panel(
        "native1k",
        49000000,
        1000,
        dict(
            rules=p / "rules.json",
            clean=c / "native1k/stock.json",
            mix=c / "balanced-native1k/stock.json",
        ),
    )
    atomic_json(root / "results.json", d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["root", "mv"]:
        p.add_argument(k, type=Path)
    main(**vars(p.parse_args()))
