"""Compare PushT SFT policies on the exact same simulator starts, condition by condition."""
import math
from statistics import NormalDist, mean

SEEDS = tuple(range(1000, 1100))
CONDITIONS = ("clean", "dark", "shadow", "noise")
WEIGHTS = ("0.01", "0.03", "0.10")


def _index(rows):
    indexed = {r["seed"]: r for r in rows}
    if len(rows) != len(SEEDS) or set(indexed) != set(SEEDS):
        raise ValueError("Require exactly one result per fixed start")
    for row in rows:
        success, steps, coverage = row["success"], row["steps"], row["coverage"]
        if type(success) is not bool or not math.isfinite(coverage):
            raise ValueError("Invalid evaluation outcome")
        if success != (coverage > 0.95) or not (0 <= coverage <= 1 + 1e-6):
            raise ValueError("Peak coverage and success disagree")
        if type(steps) is not int or not 1 <= steps <= 300 or (not success and steps != 300):
            raise ValueError("Invalid or unfinished rollout")
    return indexed


def summarize(rows):
    """Wilson interval for a single policy and condition across the fixed start set."""
    _index(rows)
    n = len(rows)
    hits = sum(row["success"] for row in rows)
    p = hits / n
    z = NormalDist().inv_cdf(0.975)
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / scale
    return dict(
        hits=hits, n=n, rate=p,
        wilson95=[max(0., center - radius), min(1., center + radius)],
        mean_peak_coverage=mean(r["coverage"] for r in rows),
        mean_steps=mean(r["steps"] for r in rows),
    )


def paired(reference, candidate):
    """Match by seed. Count changed outcomes and compute an unadjusted exact McNemar test."""
    base, other = _index(reference), _index(candidate)
    changes = [int(other[i]["success"]) - int(base[i]["success"]) for i in SEEDS]
    gains, losses = changes.count(1), changes.count(-1)
    changed = gains + losses
    tail = sum(math.comb(changed, k) for k in range(min(gains, losses) + 1))
    return dict(
        gained=gains, lost=losses, unchanged=len(SEEDS) - changed,
        delta_pp=100 * mean(changes),
        delta_mean_peak_coverage=mean(other[i]["coverage"] - base[i]["coverage"] for i in SEEDS),
        exact_p=min(1., 2 * tail / (2 ** changed)),
    )


def compare(groups):
    """Wait for complete condition sets in all three groups before comparing."""
    if any(set(groups.get(w, {})) != set(CONDITIONS) for w in WEIGHTS):
        return {}
    return {
        w: {c: paired(groups[WEIGHTS[0]][c], groups[w][c]) for c in CONDITIONS}
        for w in WEIGHTS[1:]
    }
