"""Causal training diagnostics. Only the simulator declares success."""

import numpy as np
from reward import INTERVAL, LIMIT, geometry, unpack


def measure(trace, result):
    counts = {
        "nonterminal": 0,
        "feedback": 0,
        "penalties": 0,
        "peak90": 0,
        "converted": 0,
        "flat90": 0,
        "near90": 0,
        "retreat90": 0,
        "paid_retreat90": 0,
        "bad_pose": 0,
        "false_win": 0,
        "max_imbalance": 0.0,
        "max_failed_return": None,
        "min_success_return": None,
    }
    for i, s in enumerate(unpack(trace)):
        live = result["count"][:, i] > 0
        r = result["reward"][live, i]
        hit = int(trace["hit"][i])
        c = s[:-1:INTERVAL, 8]
        retreat = np.diff(c) < -0.001
        near = c[:-1] >= 0.9
        drop = retreat & near
        _, d, a = geometry(s[:-1:INTERVAL])
        counts["nonterminal"] += len(r) - 1
        counts["feedback"] += int((abs(r[:-1]) > 0.001).sum())
        counts["penalties"] += int((r[:-1] < -0.001).sum())
        counts["peak90"] += int(np.max(s[1:, 8]) >= 0.9)
        counts["converted"] += hit
        counts["near90"] += int(near.sum())
        counts["flat90"] += int((near & (abs(np.diff(c)) < 1e-10)).sum())
        counts["retreat90"] += int(drop.sum())
        counts["paid_retreat90"] += int((drop & (r[:-1] > 1e-8)).sum())
        counts["bad_pose"] += int(
            (retreat & (np.diff(d) >= 0) & (np.diff(a) >= 0) & (r[:-1] > 1e-9)).sum()
        )
        value = float(r.sum())
        counts["false_win"] += int((value > 0) != bool(hit))
        counts["max_imbalance"] = max(
            counts["max_imbalance"], abs(value + float(result["baseline"][0, i]) - hit)
        )
        key = "min_success_return" if hit else "max_failed_return"
        counts[key] = value if counts[key] is None else (min if hit else max)(counts[key], value)
        if hit != int((s[1:, 8] > LIMIT).any()):
            raise ValueError("Episode has an incorrect success event")
    if counts["false_win"] or counts["bad_pose"] or counts["max_imbalance"] > 2e-12:
        raise ValueError("Invalid shaped reward")
    return counts
