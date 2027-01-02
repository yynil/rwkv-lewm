"""Verify pairing and archive aggregate statistics only. Never export individual failures."""

import argparse
import json
from pathlib import Path
import torch
from camera_focus import MODES
from bank import atomic_json, sha


def read(path):
    return json.loads(path.read_text())


def run(base, out):
    code = Path(__file__).parent
    data = read(out / "accepted.json")
    test = read(out / "test.json")
    assert all(k in test for k in MODES)
    for key, name in (
        ("source", "focus_data.py"),
        ("lens", "aperture.cu"),
        ("camera", "camera_focus.py"),
    ):
        assert data[key] == sha(code / name)
    for row in (data["contact"], data["replay"]):
        assert row["raw"] == row["kept"] + row["rejected"] == 12288
    assert data["test"]["faults_rejected"] == 10
    original = torch.load(base / "last.pt", map_location="cpu", weights_only=True)[
        "model"
    ]
    table = sha(base / "effect.npy")
    roots = dict(before=base, sharp=out / "sharp", focus=out / "focus")
    weights = {arm: sha(r / "last.pt") for arm, r in roots.items()}
    assert len(set(weights.values())) == 3
    configs, epochs = {}, {}
    for arm, r in roots.items():
        manifest = read(r / "query.json")
        assert (
            manifest["model"] == weights[arm]
            and manifest["effect"] == sha(r / "effect.npy") == table
        )
        if arm == "before":
            continue
        ck = torch.load(r / "last.pt", map_location="cpu", weights_only=True)
        cfg = dict(ck["config"])
        assert cfg.pop("arm") == arm and cfg.pop("data") == data
        assert cfg["base"] == weights["before"] and cfg["code"] == sha(
            code / "fit_focus.py"
        )
        assert cfg["epochs"] == 4 and cfg["batch"] == 96
        assert manifest["frozen_table_source"] == cfg["base"]
        state = ck["model"]
        assert state.keys() == original.keys()
        keys = tuple("encoder." + k + "." for k in ("view", "segment", "readout"))
        assert all(
            torch.equal(v, original[k])
            for k, v in state.items()
            if not k.startswith(keys)
        )
        assert all(
            any(
                not torch.equal(v, original[k])
                for k, v in state.items()
                if k.startswith(p)
            )
            for p in keys
        )
        assert all(v.isfinite().all() for v in state.values())
        assert (
            sum(v.numel() for k, v in state.items() if k.startswith(keys))
            == cfg["updated"]
        )
        history = read(r / "epochs.json")
        assert history == ck["history"] and len(history) == 4
        assert [k["step"] for k in history] == [253, 506, 759, 1012]
        assert ck["opt"]["state"] and all(
            int(v["step"]) == 1012 for v in ck["opt"]["state"].values()
        )
        configs[arm] = cfg
        epochs[arm] = history
    assert configs["focus"] == configs["sharp"]
    assert [k["order"] for k in epochs["focus"]] == [
        k["order"] for k in epochs["sharp"]
    ]
    contacts = read(out / "contacts.json")
    assert contacts["models"] == weights and contacts["pairs"] == 512
    assert set(contacts["modes"]) == set(MODES)
    panel, pairs = {}, {}
    first, n = 56000000, 500
    for mode in MODES:
        panel[mode] = {}
        failures = {}
        for arm in ["cv", *roots]:
            name = mode + "_one"
            row = read(out / ("hold-" + arm) / (name + ".json"))
            assert row["first"] == first and row["n"] == n
            if arm != "cv":
                assert (
                    row["model"] == weights[arm]
                    and row["mode"] == name
                    and row["planner"] == "late"
                )
                assert contacts["modes"][mode][arm]["n_pairs"] == 512
            f = row.pop("failures")
            lost = {i["seed"] for i in f}
            assert len(lost) == len(f) == n - row["success"]
            assert all(
                first <= i["seed"] < first + n and 0 <= i["peak"] <= 0.95 for i in f
            )
            assert row["reach90"] == row["success"] + sum(i["peak"] >= 0.9 for i in f)
            vis = row["visibility"]
            assert vis["n"] == n and vis["frames"] == round(row["mean_steps"] * n)
            assert 0 <= vis["full_success"] <= min(vis["full"], row["success"])
            failures[arm] = lost
            row["conversion90"] = (
                row["success"] / row["reach90"] if row["reach90"] else None
            )
            panel[mode][arm] = {
                k: v
                for k, v in row.items()
                if k not in ("first", "model", "mode", "planner", "elapsed")
            }
        a, b = failures["sharp"], failures["focus"]
        pairs[mode] = dict(
            both=n - len(a | b),
            focus_only=len(a - b),
            sharp_only=len(b - a),
            neither=len(a & b),
        )
        print(mode, [v["success"] for v in panel[mode].values()], pairs[mode])
    passive, phase, finish = {}, {}, {}
    for arm in roots:
        v = read(out / f"passive-{arm}.json")
        assert set(v["modes"]) == set(MODES) and v["n"] == 9946
        assert v["horizons"] == [1, 2, 4] and v["model"] == weights[arm]
        passive[arm] = v
        h = read(out / f"phase-{arm}" / "phase.json")
        assert h["n"] == n and h["model"] == weights[arm]
        assert (
            sum(k["frames"] for k in h["groups"].values())
            == h["frames"]
            == panel["hunting"][arm]["visibility"]["frames"]
        )
        assert (
            sum(k["success_steps"] for k in h["groups"].values())
            == h["success"]
            == panel["hunting"][arm]["success"]
        )
        phase[arm] = h
        d = read(out / f"end-{arm}" / "diagnostic.json")
        assert d["model"] == weights[arm] and d["n"] == n and d["first"] == first
        assert d["timeouts"] == n - panel["clear"][arm]["success"]
        finish[arm] = d
    assert len({tuple(p["turns"]) for p in passive.values()}) == 1
    result = dict(
        task="gym_pusht/PushT-v0",
        simulated=True,
        controllers=["cv", "before", "sharp", "focus"],
        starts=[first, first + n - 1],
        episodes=4 * n * len(MODES),
        max_steps=300,
        criterion="coverage > 0.95",
        optical_checks=test,
        training_data=data,
        paired_config=configs["focus"],
        response_table=table,
        models=weights,
        training=epochs,
        closed_loop=panel,
        focus_vs_sharp=pairs,
        same_motion=passive,
        contacts=contacts,
        hunting_last_actions=phase,
        clear_readout_on_timeouts=finish,
    )
    atomic_json(out / "results.json", result)
    assert read(out / "results.json") == result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
