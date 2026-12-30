"""Vary only the number of actions consumed from a 50-action PushT plan."""
import hashlib
import math

import numpy as np

PLAN = 50
STRIDE = 5
HORIZON = 300
PERIODS = (50, 25, 10, 5)
STAGES = ("sft", "ppo")
SEEDS = tuple(range(1000, 1100))
BLOCK = 25
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 31025


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class PeriodActor:
    """Delegate observations, sampling and recurrent transitions to the fitted actor.

    The original actor uses its time argument only to index a 50-action plan.
    We pass an offset within the executed prefix. Extra draws use their own
    time-indexed generator so the original stream at 0, 50, ... is unchanged.
    """

    def __init__(self, actor, period):
        require(period in PERIODS, "unexpected execution period")
        self.actor = actor
        self.period = period

    def reset(self, n, intervene, seed):
        require(not intervene and not self.actor.mask_world, "clean evaluation only")
        self.actor.reset(n, False, seed)
        self.seed = seed
        self.n = n
        self.t = 0
        self.plans = 0
        self.start_sha = None
        self.first_plan_sha = None

    def act(self, rgb, pos, t):
        require(t == self.t and 0 <= t < HORIZON, "observation clock changed")
        phase = t % self.period
        if t == 0:
            self.start_sha = digest(rgb, pos)
        if phase == 0 and t % PLAN:
            import torch

            original = self.actor.gen
            # The original rank seed identifies the fixed, ordered 25-row batch.
            extra_seed = 2_000_000 + HORIZON * self.seed + t
            self.actor.gen = torch.Generator(device=original.device).manual_seed(extra_seed)
            try:
                actions = self.actor.act(rgb, pos, phase)
            finally:
                self.actor.gen = original
        else:
            actions = self.actor.act(rgb, pos, phase)
        if phase == 0:
            self.plans += 1
            plan = self.actor.plan
            require(plan.shape == (self.n, PLAN, 2) and np.isfinite(plan).all(),
                    "expected 50 finite 2-D actions")
            if not t:
                self.first_plan_sha = digest(plan)
        require(np.array_equal(actions, self.actor.plan[:, phase:phase + STRIDE]),
                "incorrect slice from the current plan")
        self.t += STRIDE
        return actions

    def advance(self, delta, alive):
        # Never condition the recurrent state on discarded predictions.
        self.actor.advance(delta, alive)


def validate_rows(rows, seeds=SEEDS):
    require([r["seed"] for r in rows] == list(seeds), "unpaired starts")
    for r in rows:
        require(0 <= r["coverage"] <= 1.000001, "invalid peak coverage")
        require(r["success"] == (r["coverage"] > 0.95), "wrong success threshold")
        require(1 <= r["steps"] <= HORIZON and (r["success"] or r["steps"] == HORIZON),
                "unexpected termination")
        require(0 <= r["outside"] <= r["steps"], "invalid action bounds count")


def contrast(a, b):
    """A minus B. Resample entire paired starts, keeping both outcomes together."""
    validate_rows(a)
    validate_rows(b)
    only_a = sum(x["success"] and not y["success"] for x, y in zip(a, b))
    only_b = sum(y["success"] and not x["success"] for x, y in zip(a, b))
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    delta = np.array([x["coverage"] - y["coverage"] for x, y in zip(a, b)])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(delta, (BOOTSTRAPS, len(delta)), replace=True).mean(axis=1)
    return {
        "only_a": only_a,
        "only_b": only_b,
        "success_pp": 100 * (only_a - only_b) / len(a),
        "mcnemar_two_sided": min(1.0, 2 * tail / 2**n),
        "peak_coverage_pp": float(delta.mean() * 100),
        "coverage_paired_95_pp": (100 * np.quantile(draws, [.025, .975])).tolist(),
        "higher": int((delta > 0).sum()),
        "lower": int((delta < 0).sum()),
        "tied": int((delta == 0).sum()),
    }


def replay_check(current, original):
    validate_rows(current)
    validate_rows(original)
    pairs = list(zip(current, original))
    return {
        "identical_rows": sum(a == b for a, b in pairs),
        "different_successes": sum(a["success"] != b["success"] for a, b in pairs),
        "max_coverage_difference": max(abs(a["coverage"] - b["coverage"]) for a, b in pairs),
    }


def comparisons(groups):
    """Ten preplanned comparisons, using the rerun 50-step control throughout."""
    expected = {(stage, k) for stage in STAGES for k in PERIODS}
    require(set(groups) == expected, "need all eight groups")
    result = {}
    for stage in STAGES:
        for k in PERIODS[1:]:
            result[f"{stage}_{k}_minus_50"] = contrast(groups[stage, k], groups[stage, 50])
    for k in PERIODS:
        result[f"ppo_minus_sft_{k}"] = contrast(groups["ppo", k], groups["sft", k])
    return result
