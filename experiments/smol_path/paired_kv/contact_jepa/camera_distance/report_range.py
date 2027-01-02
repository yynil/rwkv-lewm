"""Aggregate only. No individual records, camera traces or checkpoint files."""

import argparse
from pathlib import Path
import json
import statistics
from bank import sha, atomic_json


def load(p):
    return json.loads(p.read_text())


def run(out, lens):
    hashes = [sha(lens / "mix/last.pt"), sha(out / "model/last.pt")]
    manifest = load(out / "data/accepted.json")
    assert manifest["base"] == hashes[0]
    epochs = load(out / "model/epochs.json")
    assert len(epochs) == 4 and epochs[-1]["steps"] == 1996
    summary = dict(
        data=manifest,
        epochs=epochs,
        mean_ms=statistics.mean(h["ms"] for h in epochs),
        peak_MiB=max(h["peak_MiB"] for h in epochs),
        panels={},
        paired={},
        passive={},
    )

    def panel(name, folder, mode, n, first, model, visibility=True):
        x = load(folder / (mode + ".json"))
        assert x["n"] == n and x["first"] == first and x["model"] == model
        lost = {v["seed"] - first for v in x["failures"]}
        assert len(lost) == n - x["success"] and lost <= set(range(n))
        stuff = {
            k: x[k]
            for k in [
                "model",
                "first",
                "n",
                "success",
                "peak",
                "reach90",
                "regress",
                "mean_steps",
                "pose_mae",
            ]
        }
        if visibility:
            obs = load(folder / (mode + "-visibility.json"))
            assert obs["n"] == n and abs(n * x["mean_steps"] - obs["steps"]) < 1e-5
            stuff["visibility"] = {
                k: len(v) if k in ["any_out", "no_full_view", "border"] else v
                for k, v in obs.items()
            }
        summary["panels"].setdefault(name, {})[mode] = stuff
        return lost

    def pair(k, old, new):
        summary["paired"][k] = dict(
            won=len(old - new), lost=len(new - old), both_failed=len(old & new)
        )

    for r in [90, 95, 100, 105, 110, 125]:
        m = f"flat{r:03d}_one"
        results = [
            panel(k, out / k, m, 100, 42000000, tag)
            for k, tag in zip(
                ["rules", "rails", "before", "after"], ["rules", "rules", *hashes]
            )
        ]
        pair("first/" + m, *results[-2:])
        pair("rails/" + m, *results[:2])
        if r in (90, 100, 125):
            rules = [
                panel(k, out / k, m, 500, 54000000, "rules")
                for k in ("hold-rules", "hold-rails")
            ]
            pair("hold-rails/" + m, *rules)
            pair(
                "new/" + m,
                *[
                    panel(k, out / k, m, 500, 54000000, h)
                    for k, h in zip(["hold-before", "hold-after"], hashes)
                ],
            )
    for m in ["locked_two", "travel_two"]:
        pair(
            "tilted/" + m,
            *[
                panel(k, out / k, m, 500, 53000000, h)
                for k, h in zip(["before", "after"], hashes)
            ],
        )
    for k, h in zip(["before", "after"], hashes):
        probe = load(out / k / "probe.json")
        assert probe["model"] == h and probe["n"] == 9946
        summary["passive"][k] = probe
    for path, m in [("mixed", "mix_two"), ("balanced-native", "stock")]:
        pair(
            "guard/" + m,
            panel(
                "guard-before",
                lens / "tests" / path,
                m,
                500,
                51000000,
                hashes[0],
                False,
            ),
            panel("guard-after", out / "guard", m, 500, 51000000, hashes[1], False),
        )
    atomic_json(out / "results.json", summary)
    for name, row in summary["panels"].items():
        print(name, {k: v["success"] for k, v in row.items()})
    print(summary["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("out", "lens"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
