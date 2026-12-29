"""Aggregate diagnostic metrics for matched SO-100 validation windows.

Each input has H and Z spectra and an errors mapping with means and horizons.
Raw trajectories, activations and checkpoints are unnecessary.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

BRANCHES = {
    "one": "persistence",
    "direct": "static",
    "free": "static",
    "history": "history_static",
}
SPECTRUM = ("energy", "erank_cov", "erank_svd", "top1", "top10")
WEIGHTS = ("0.01", "0.03", "0.10")


def _ratio(x, y):
    return x / y if y > 0 else None


def action_metrics(correct, shuffled, baseline):
    """Positive shuffle deltas indicate larger error when the actions are mismatched."""
    if not all(math.isfinite(v) and v >= 0 for v in (correct, shuffled, baseline)):
        raise ValueError("MSE must be finite and nonnegative")
    delta = shuffled - correct
    return {
        "correct": correct,
        "shuffled": shuffled,
        "baseline": baseline,
        "mse_ratio": _ratio(correct, baseline),
        "shuffle_delta": delta,
        "shuffle_pct": _ratio(100 * delta, correct),
    }


def summarize(validation):
    """Use each branch's own anchor and report the ratio of aggregate errors."""
    result = {k: validation[k] for k in ("epoch", "windows", "bn")}
    for site in ("H", "Z"):
        spectrum = {k: validation[site][k] for k in SPECTRUM}
        if not all(math.isfinite(v) for v in spectrum.values()):
            raise ValueError(f"Invalid {site} spectrum")
        result[site] = spectrum
    errors = validation["errors"]
    for branch, reference in BRANCHES.items():
        correct, shuffled, baseline = (
            errors[k] for k in (branch, branch + "_shuffled", reference)
        )
        terminal = "t32" if branch == "history" else "t64"
        if (not {"mean", terminal} <= correct.keys()
                or not correct.keys() == shuffled.keys() == baseline.keys()):
            raise ValueError(f"Missing or inconsistent horizons in {branch}")
        result[branch] = {
            t: action_metrics(correct[t], shuffled[t], baseline[t]) for t in correct
        }
    return result


def _difference(x, y):
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise ValueError("Metric keys differ")
        return {k: _difference(v, y[k]) for k, v in x.items()}
    return None if x is None or y is None else x - y


def matched_deltas(runs):
    """Compare only complete triples. Callers verify the split and window order."""
    indexed = {}
    for weight in WEIGHTS:
        rows = runs.get(weight, [])
        indexed[weight] = {row["epoch"]: row for row in rows}
        if len(indexed[weight]) != len(rows):
            raise ValueError("Duplicate epoch")
    common = set.intersection(*(set(records) for records in indexed.values()))
    results = []
    for epoch in sorted(common):
        base = indexed[WEIGHTS[0]][epoch]
        diff = {"epoch": epoch}
        for other in WEIGHTS[1:]:
            row = indexed[other][epoch]
            if (row["bn"], row["windows"]) != (base["bn"], base["windows"]):
                raise ValueError("BN setting or validation size differs")
            diff[other] = {
                k: _difference(row[k], base[k]) for k in ("H", "Z", *BRANCHES)
            }
        results.append(diff)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="One epoch's aggregate validation JSON")
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.validation.read_text())), indent=2, allow_nan=False))
