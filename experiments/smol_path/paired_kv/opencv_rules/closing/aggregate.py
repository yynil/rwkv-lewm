"""Aggregate the paired ablation and optional private replay."""

import json
from pathlib import Path
from statistics import median

import numpy as np


def load(name):
    return json.loads(Path(name).read_bytes())


def intervals(rows):
    # Resample start IDs, keeping both training seeds together.
    pairs = {}
    for r in rows:
        v = r["visual"]
        score = int(v["hit"]) - int(r["row"]["success"]) if v else 0
        pairs.setdefault(r["row"]["seed"], {})[r["seed"]] = score
    assert all(sorted(pair) == [1000, 2000] for pair in pairs.values())
    effects = [sum(x.values()) / 2 for x in pairs.values()]
    draws = np.random.default_rng(1978).choice(effects, (10000, len(pairs)))
    return np.quantile(draws.mean(1) * 100, [0.025, 0.975]).round(2).tolist()


def summary(rows, hold):
    failed = [x for x in rows if not x["row"]["success"]]
    visits = [x for x in rows if x["oracle"]]
    missed = [x for x in failed if x["entry"]]
    out = dict(
        episodes=len(rows),
        wins=len(rows) - len(failed),
        steps=sum(x["row"]["steps"] for x in rows),
        reached90=sum(x["row"]["reach90"] for x in rows),
        failed_after90=len(missed),
        failed_after90_slip=sum(x["row"]["slip"] for x in missed),
        failed_after90_stall24=sum(x["row"]["stall24"] for x in missed),
        failed_after90_slip_in_chunk=sum(x["entry"]["same_block_lost"] for x in missed),
        failed_after90_back_first=sum(x["oracle"]["first"] == "back" for x in missed),
        eligible_at90=len(visits),
        original_next8=sum(
            x["row"]["success"] and x["row"]["steps"] <= x["oracle"]["start"] + 8
            for x in visits
        ),
        hold_next8=sum(hold[x["seed"], x["row"]["seed"]]["hold8"] for x in visits),
        rule_next8=sum(
            x["oracle"]["hit"] and x["oracle"]["steps"] <= 8 for x in visits
        ),
        visual_gain_scene_bootstrap_95_pp=intervals(rows),
    )
    for tag in ("oracle", "boundary", "visual"):
        active = [x for x in rows if x[tag]]
        won = [x for x in active if x[tag]["hit"]]
        saved = sum(not x["row"]["success"] for x in won)
        lost = sum(x["row"]["success"] and not x[tag]["hit"] for x in active)
        out[tag] = dict(
            switched=len(active),
            switch_wins=len(won),
            rescued=saved,
            lost=lost,
            final_wins=out["wins"] + saved - lost,
            median_remaining_steps_to_success=median(x[tag]["steps"] for x in won),
        )
    return out


def analyze():
    assert __debug__
    trials = load("variants.json")
    assert len(trials) == 1600
    groups = {1000: "fixed", 73000: "reserved"}
    results = {"rules": {}}
    for tag in sorted({x["name"] for x in trials}):
        results["rules"][tag] = {}
        for first, name in groups.items():
            g = [x for x in trials if x["panel"] == first and x["name"] == tag]
            assert sorted(x["scene"] for x in g) == list(range(first, first + 100))
            results["rules"][tag][name] = dict(
                wins=sum(x["success"] for x in g),
                steps=sum(x["n"] for x in g),
                reached90=sum(x["first90"] is not None for x in g),
                slips=sum(x["slip"] for x in g),
            )
    if Path("fork400.json").exists():
        data = load("fork400.json")
        hold = {(x["seed"], x["scene"]): x for x in load("verify_switch.json")}
        assert len(data) == len(hold) == 400
        for r in data:
            v = r["visual"]
            d = hold[r["seed"], r["row"]["seed"]]
            assert d["trigger"] == (v["start"] if v else None)
            assert d["result"] == (v["hit"] if v else r["row"]["success"])
        results["handover"] = {"all": summary(data, hold)}
        for first, name in groups.items():
            g = [x for x in data if x["panel"] == first]
            assert len(g) == 200
            results["handover"][name] = summary(g, hold)
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, sort_keys=True, allow_nan=False))
