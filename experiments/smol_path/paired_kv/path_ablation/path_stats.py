"""Matched comparisons for two fits evaluated on common PushT starts."""
import numpy as np

from verify_paths import ARMS, SEEDS, stack

TITLES = {
    "full": "Both paths",
    "reset": "Reset history",
    "no_world": "Mask world",
    "no_direct": "Mask direct vision",
    "neither": "Mask both",
}


def paired_delta(changes):
    """Resample scene IDs within a split, carrying both fixed training seeds."""
    rng = np.random.default_rng(631508)
    scores = np.zeros(20_000)
    scenes = 0
    for panel in changes:
        assert panel.ndim == 2 and panel.shape[0] == len(SEEDS)
        by_scene = panel.mean(0)
        n = len(by_scene)
        draw = rng.integers(0, n, (len(scores), n))
        scores += by_scene[draw].sum(1)
        scenes += n
    low, high = np.quantile(100*scores/scenes, [.025, .975])
    return float(100*np.concatenate(changes, axis=1).mean()), float(low), float(high)


def analyze(panels):
    def all_rows(arm, field):
        return np.column_stack([stack(b, arm, field) for b in panels.values()])

    out = {}
    base = all_rows("full", "success")
    for arm in ARMS:
        success = all_rows(arm, "success")
        reach = all_rows(arm, "reach90")
        peak = all_rows(arm, "coverage")
        curves = np.vstack([batch[s, arm]["curves"] for blocks in panels.values()
                            for batch in blocks for s in SEEDS])
        motion = np.vstack([batch[s, arm]["motion"] for blocks in panels.values()
                            for batch in blocks for s in SEEDS])
        assert motion.shape == (success.size, 2)
        assert curves.shape == (success.size, 300)
        assert np.isclose(peak.mean(), curves[:,-1].mean())
        assert (curves[:,-1] > .95).sum() == success.sum()
        assert (curves[:,-1] >= .9).sum() == reach.sum()
        assert not (success & ~reach).any()
        diff = paired_delta([stack(b,arm,"success").astype(float) - stack(b,"full","success")
                             for b in panels.values()])
        cov_diff = paired_delta([stack(b,arm,"coverage") - stack(b,"full","coverage")
                                 for b in panels.values()])
        out[arm] = dict(n=success.size, successes=int(success.sum()), rate=100*success.mean(),
                        moved=int(motion[:,0].sum()), gain=100*motion[:,1].mean(),
                        outside=int(all_rows(arm, "outside").sum()),
                        by_fit=success.sum(1), reach=int(reach.sum()), peak=100*peak.mean(),
                        stalls=int(all_rows(arm, "stall24").sum()), delta=diff, peak_delta=cov_diff,
                        steps=int(all_rows(arm,"steps").sum()), calls=int(all_rows(arm,"calls").sum()),
                        same=int((base & success).sum()), lost=int((base & ~success).sum()),
                        gained=int((~base & success).sum()), curves=100*curves.mean(0),
                        solved=100*(curves > .95).mean(0))
    return out


def compare_after_eight(panels):
    # At the second decision the frame, position and flow draw still coincide.
    # Compare commands in the common executed part of that second plan.
    shift = []
    for blocks in panels.values():
        for b in blocks:
            for s in SEEDS:
                for x, y in zip(b[s,"full"]["head"], b[s,"reset"]["head"], strict=True):
                    n = min(len(x), len(y))
                    if n > 8:
                        shift.append(np.linalg.norm(x[8:n].astype(float) - y[8:n], axis=1).mean())
    return np.array(shift)


def interval(delta):
    estimate, lo, hi = delta
    return f"{estimate:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def result_tables(out):
    n = out["full"]["n"]
    rows = [
        "| Condition | Fit 1000 | Fit 2000 | Success | Change in pp [95% CI] | Mean peak | Reached 90% | Stalled 24 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, v in out.items():
        a, b = v["by_fit"]
        change = interval(v["delta"]) if arm != "full" else "reference"
        rows.append(f'| {TITLES[arm]} | {a}/{n//2} | {b}/{n//2} | {v["successes"]}/{n} '
                    f'({v["rate"]:.2f}%) | {change} | {v["peak"]:.2f}% | {v["reach"]} | {v["stalls"]} |')
    rows.extend(["", "| Condition | Both succeed | Lost | Gained | Both fail | Peak change in pp [95% CI] |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, v in out.items():
        if arm == "full":
            continue
        failures = n - v["same"] - v["lost"] - v["gained"]
        rows.append(f'| {TITLES[arm]} | {v["same"]} | {v["lost"]} | {v["gained"]} | {failures} '
                    f'| {interval(v["peak_delta"])} |')
    return rows
