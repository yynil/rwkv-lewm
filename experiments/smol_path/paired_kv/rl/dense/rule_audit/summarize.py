"""Reconcile each branch with its screened event. Export aggregate counts only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from reward import Scale, potential


def summary(shards, root):
    total = Counter()
    for batch in shards:
        total.update(batch["stats"])
    cuts = []
    arrivals = []
    tails = Counter()
    trajectories = 0
    gt = Counter()
    for batch in shards:
        key = f"{batch['arm']}_{batch['run']}_{batch['j']:03d}"
        events = [
            e
            for e in batch["events"]
            if set(e["kind"]) & {"late", "peak", "mix", "conflict", "harm"}
        ]
        if events:
            turns = json.loads((root / "results" / (key + ".json")).read_text())
            assert [r["ev"] for r in turns] == events
            for row in turns:
                e = row["ev"]
                d = row["data"]
                with_suffix = "late" in e["kind"] and not e["win"]
                assert set(d) == ({"O", "H", "R", "HS"} if with_suffix else {"O", "H", "R"})
                for b in d.values():
                    assert b["hit"] == (b["final"] > 0.95)
                    assert e["t"] + b["steps"] <= 300 if b["hit"] else e["t"] + b["steps"] == 300
                assert abs(e["r"] - d["O"]["r"]) < 1e-9 and abs(e["end"] - d["O"]["after8"]) < 1e-9
                if with_suffix:
                    assert (
                        abs(d["HS"]["r"] - d["H"]["r"]) < 1e-9
                        and abs(d["HS"]["after8"] - d["H"]["after8"]) < 1e-9
                    )
            cuts.extend(turns)
        v = json.loads((root / "landing" / (key + ".json")).read_text())
        assert len(v) == 32
        with np.load(root / "scratch" / (key + ".npz"), allow_pickle=False) as npz:
            z = {
                k: npz[k]
                for k in (
                    "lengths",
                    "state",
                    "seeds",
                    "reward",
                    "scale",
                    "hit",
                    "advantage",
                    "win_weight",
                )
                if k in npz
            }
            off = 0
            for i, n in enumerate(z["lengths"]):
                s = z["state"][off : off + n + 1, 8]
                off += n + 1
                gt["ever"] += int(s.max() >= 0.9)
                gt["timeout90"] += int(s.max() >= 0.9 and not z["hit"][i])
                gt["only_terminal_hit"] += int(s[:-1].max() < 0.90 and z["hit"][i])
                touched = np.flatnonzero(s[:-1] >= 0.90)
                if not len(touched):
                    assert v[i] is None
                    continue
                x = v[i]
                t = x["t"]
                assert x["batch"] == key and x["i"] == i and x["seed"] == z["seeds"][i]
                assert t == touched[0] and x["ot"] == (n if z["hit"][i] else 301)
                assert x["h"] == min(300, 8 * (1 + t // 8)) and x["c"] == s[min(n, x["h"])]
                assert x["r"] == z["reward"][t // 8, i]
                assert (
                    x["coef"]
                    == z["advantage" if "advantage" in z else "win_weight"].reshape(-1, 32)[
                        t // 8 if "advantage" in z else 0, i
                    ]
                )
                # Re-score the actual tail after first arrival, using the same episode history.
                # Exclude terminal settlement and any transition starting exactly at arrival.
                if t % 8 and x["h"] < x["ot"] and x["h"] < 300 and x["r"] > 1e-8:
                    start = off - n - 1
                    phi = potential(
                        z["state"][start : start + x["h"] + 1],
                        Scale(**json.loads(str(z["scale"]))),
                    ).sum(axis=1)
                    assert abs(phi[-1] - phi[t // 8 * 8] - x["r"]) < 2e-12
                    tail = phi[-1] - phi[t]
                    for label, selected in (
                        ("all", True),
                        ("slip", x["c"] < 0.9 and x["peak"] - x["c"] >= 0.02),
                    ):
                        if not selected:
                            continue
                        tails[label + "_n"] += 1
                        if tail < -1e-8:
                            tails[label + "_negative"] += 1
                            tails[label + "_positive_weight"] += int(x["coef"] > 0)
                            tails[label + "_rule_finishes"] += int(x["nt"] <= x["h"])
                            tails[label + "_rule_finishes_and_weight"] += int(
                                x["nt"] <= x["h"] and x["coef"] > 0
                            )
                            tails[label + "_rule_finishes_weight_and_timed_out"] += int(
                                x["nt"] <= x["h"] and x["coef"] > 0 and x["ot"] > 300
                            )
                arrivals.append(x)
            trajectories += len(z["hit"])
    assert trajectories == total["episodes"] and len(arrivals) + gt["only_terminal_hit"] == gt[
        "ever"
    ] - (gt["timeout90"] - sum(x["ot"] > 300 for x in arrivals))

    def pair(sel, key):
        tally = Counter()
        delays = []
        for row in sel:
            ev, d = row["ev"], row["data"]
            a, b = d["O"], d[key]
            label = (
                "both"
                if a["hit"] and b["hit"]
                else "neither"
                if not a["hit"] and not b["hit"]
                else "logged_only"
                if a["hit"]
                else "other_only"
            )
            tally[label] += 1
            if label == "both":
                delays.append(a["steps"] - b["steps"])
            if a["r"] > b["r"] + 1e-8:
                tally["higher_r"] += 1
                tally["higher_r_" + label] += 1
                if label == "other_only":
                    tally["alt_r_nonpositive"] += int(b["r"] <= 1e-8)
                    tally["positive_weight"] += int(ev["coef"] > 0)
                    tally["same_suffix_confirmed"] += int("HS" in d and d["HS"]["hit"])
                    tally["rule_also_wins"] += int(d["R"]["hit"])
                    tally["strictly_failed_in_archive"] += int(not ev["win"])
        if delays:
            tally["median_extra_steps_if_both"] = median(delays)
        return dict(tally)

    kinds = {}
    for kind in ("late", "peak", "harm", "mix", "conflict"):
        group = [r for r in cuts if kind in r["ev"]["kind"]]
        if not group:
            continue
        assert len(group) == len(
            {(x["ev"]["batch"], x["ev"]["i"], x["ev"]["t"] if kind == "mix" else 0) for x in group}
        )
        kinds[kind] = {
            "n": len(group),
            "wins": sum(r["ev"]["win"] for r in group),
            "positive_weight": sum(r["ev"]["coef"] > 0 for r in group),
            "hold": pair(group, "H"),
            "rule": pair(group, "R"),
        }
        if kind == "late":
            fixed = [r["data"] for r in group if "HS" in r["data"]]
            kinds[kind]["suffix"] = {
                "trials": len(fixed),
                "won": sum(d["HS"]["hit"] for d in fixed),
                "inversions": sum(
                    d["HS"]["hit"] and d["O"]["r"] > d["H"]["r"] + 1e-8 for d in fixed
                ),
            }

    def conference(rows):
        return {
            "n": len(rows),
            "weight": sum(x["coef"] > 0 for x in rows),
            "by_boundary": sum(x["ot"] <= x["h"] for x in rows),
            "rule_by_boundary": sum(x["nt"] <= x["h"] for x in rows),
            "wins": sum(x["ot"] <= 300 for x in rows),
            "rule_wins": sum(x["nt"] <= 300 for x in rows),
            "recover": sum(x["ot"] > 300 >= x["nt"] for x in rows),
            "lost": sum(x["nt"] > 300 >= x["ot"] for x in rows),
            "within8": sum(x["ot"] <= min(300, x["t"] + 8) for x in rows),
            "rule_within8": sum(x["nt"] <= min(300, x["t"] + 8) for x in rows),
            "within24": sum(x["ot"] <= min(300, x["t"] + 24) for x in rows),
            "rule_within24": sum(x["nt"] <= min(300, x["t"] + 24) for x in rows),
        }

    overs = [
        x
        for x in arrivals
        if x["h"] < x["ot"] and x["r"] > 1e-8 and x["c"] < 0.9 and x["peak"] - x["c"] >= 0.02
    ]
    display = [
        "batches",
        "episodes",
        "wins",
        "actions",
        "decisions",
        "nonterminal",
        "positive",
        "strict",
        "strict_rpos",
        "bad",
        "bad_trained",
        "bad_rpos",
        "bad_won",
        "bad_trained_failed",
        "bad_rawpos",
        "bad_tdpos",
        "bad_flipped_final",
        "bad_pos_negtd",
        "bad_flipped_norm",
        "bad_mass",
        "bad_slots",
        "stall",
        "stall_rpos",
        "stall_trained",
        "stall_mass",
        "stall_slots",
        "high",
        "drop90",
        "paid90_n",
        "posdrop",
        "fargoal",
        "over_n",
        "severe_n",
    ]
    return {
        "audit": {k: total[k] for k in display},
        "forks": len(cuts),
        "strata": kinds,
        "arrivals": conference(arrivals),
        "arrival_slips": conference(overs),
        "coverage": dict(gt),
        "tail_signs": dict(tails),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("counts.json"))
    args = p.parse_args()
    groups = {}
    pool = []
    for file in args.datasets:
        stream = json.loads(file.read_text())
        arm, lo, hi = file.stem.split("_")
        assert {(r["arm"], r["run"], r["j"]) for r in stream} == {
            (arm, name, j)
            for name in ("D-1000", "Drep-1000", "D-2000", "Drep-2000")
            for j in range(int(lo), int(hi) + 1)
        }
        assert len(stream) == 4 * (int(hi) - int(lo) + 1)
        groups[file.stem] = stream
        pool += stream
    assert len({(x["arm"], x["run"], x["j"]) for x in pool}) == len(pool)
    groups["pooled"] = pool
    report = {k: summary(v, args.root) for k, v in groups.items()}
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n")
    print(report["pooled"]["audit"])
    print(report["pooled"]["arrivals"])
    print(report["pooled"]["coverage"])


if __name__ == "__main__":
    main()
