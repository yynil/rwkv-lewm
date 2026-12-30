"""Recompute PushT study statistics and optionally audit the paired rollouts.

Pass a local copy of nellopai/pusht-vla/results/runs from revision
65f9c159419132a76678bc2dd4c3cf6fbfefd505. No downloads or model loading.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def paper_records(directory):
    def count(group, seed, steps=20000, interval=8):
        name = f"smolvla_{group}_s{seed}_{steps:06d}_a{interval}_n100.json"
        data = read(directory / name)
        hits = data["successes"]
        meta = data["overall"]
        require(
            len(hits) == len(data["max_rewards"]) == meta["n_episodes"] == 100
            and all(type(x) is bool for x in hits)
            and data["instruction"] == "Push the T-shaped block onto the T-shaped target."
            and math.isclose(sum(hits), meta["pc_success"], abs_tol=1e-9)
            and sum(hits) == meta["n_success"],
            f"Invalid episode record {name}",
        )
        return sum(hits)

    result = {}
    for group, seeds in [("full", [1000, 2000, 3000]), ("visionft", [1000, 2000, 3000, 4000])]:
        rates = {s: count(group, s) for s in seeds}
        result[group] = dict(
            successes_per_100=rates,
            mean_percent=statistics.mean(rates.values()),
            sample_sd_pp=statistics.stdev(rates.values()),
        )
    result["frozen_seed1000_execute8"] = {
        step: count("full", 1000, step) for step in (5000, 10000, 15000, 20000)
    }
    result["frozen_seed1000_execute50"] = count("full", 1000, interval=50)
    return result


def audit_rollouts(original, audit):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from action_periods import contrast, validate_rows

    def summary(rows):
        validate_rows(rows)
        return dict(
            successes=sum(r["success"] for r in rows),
            mean_peak_percent=100 * statistics.mean(r["coverage"] for r in rows),
            reached_80=sum(r["coverage"] >= 0.8 for r in rows),
            reached_90=sum(r["coverage"] >= 0.9 for r in rows),
        )

    results = {}
    rows = {}
    spec = read(original / "complete.json")["spec"]
    for model in ("SmolVLA", "Hybrid"):
        ref = read(original / f"{model}-10.json")
        for interval in (10, 8):
            shards = [read(audit / "matched" / f"{model}-{interval}-{i}.json") for i in range(4)]
            key = f"{model}-{interval}"
            for i, part in enumerate(shards):
                validate_rows(part["rows"], range(1000 + 25 * i, 1025 + 25 * i))
                require(part["start_sha"] == ref["starts"][i], "Start mismatch")
                require(part["first_plan_sha"] == ref["first_plans"][i], "First plan mismatch")
                if interval == 8:
                    require(part["trained"] == spec["trained"][model], "Checkpoint mismatch")
            rows[key] = [row for part in shards for row in part["rows"]]
            results[key] = summary(rows[key])
            if interval == 10:
                for x, y in zip(rows[key], ref["rows"], strict=True):
                    require(
                        all(x[k] == y[k] for k in ("seed", "success", "steps", "outside"))
                        and abs(x["coverage"] - y["coverage"]) < 1e-12,
                        "Failed 10-step replay",
                    )
    results["paired_8"] = contrast(rows["Hybrid-8"], rows["SmolVLA-8"])
    for model in ("Hybrid", "SmolVLA"):
        results[f"{model}_8_vs_10"] = contrast(rows[f"{model}-8"], rows[f"{model}-10"])
    for interval in (8, 10):
        reference = read(original / "Hybrid-10.json")
        cleared = []
        for i in range(4):
            shard = read(audit / "reset" / f"Hybrid-{interval}-{i}.json")
            require(
                shard["start_sha"] == reference["starts"][i]
                and shard["first_plan_sha"] == reference["first_plans"][i]
                and shard["trained"] == spec["trained"]["Hybrid"],
                "Different reset intervention inputs",
            )
            cleared.extend(shard["rows"])
        results[f"reset_{interval}"] = summary(cleared)
        results[f"history_vs_reset_{interval}"] = contrast(rows[f"Hybrid-{interval}"], cleared)
    anchors = None
    for name, sha in [
        ("ours", spec["trained"]["SmolVLA"]),
        ("Hybrid", spec["trained"]["Hybrid"]),
        ("base", spec["weights"]),
        ("jubba", "cd4533e3ed255991c0c4941c4c80e30eec2949b03558ed46ede7d787c8b86f46"),
    ]:
        run = read(audit / f"ten-{name}.json")
        require(
            (run["weights"], run["period"], run["seed"], run["plan"], run["flow"])
            == (sha, 8, 1000, 50, 10),
            "Unexpected control protocol",
        )
        starts = [(p["initial"], p["noise"], p["calls"]) for p in run["parts"]]
        require(len(starts) == 10 and (anchors is None or starts == anchors), "Unpaired controls")
        anchors = starts
        rows[name] = run["rows"]
        results[f"batch10_{name}"] = summary(rows[name])
    results["external_vs_ours"] = contrast(rows["jubba"], rows["ours"])
    results["hybrid_vs_ours"] = contrast(rows["Hybrid"], rows["ours"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_runs", type=Path)
    parser.add_argument("--local", type=Path, nargs=2, metavar=("PAIRED_RUN", "AUDIT_RUN"))
    args = parser.parse_args()
    report = {"published_records": paper_records(args.paper_runs)}
    if args.local:
        report["simulation"] = audit_rollouts(*args.local)
    print(json.dumps(report, indent=2, allow_nan=False))
