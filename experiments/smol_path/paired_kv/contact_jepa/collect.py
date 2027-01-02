"""Export a whitelist of aggregate metrics only, with panel and completion checks."""

import argparse
import json
from pathlib import Path
from bank import atomic_json
from closed import PANELS


def collect(root):
    def get(name):
        return json.loads((root / (name + ".json")).read_text())

    report = {k: get(k) for k in ["data", "epochs", "query", "counterfactual", "lever"]}
    assert report["query"]["step"] == report["epochs"][-1]["step"]
    assert len(report["epochs"]) == report["query"]["epoch"] == 3
    assert report["counterfactual"]["probes"] == report["query"]["probes"] == 228
    report["query"].pop("responses")
    for key in [*PANELS, "blank", "moved"]:
        first, n = PANELS.get(key, PANELS["fresh"])
        rows = get(key)
        for h in [1, 4] if key in PANELS else [4]:
            rows["online" + str(h)] = get(f"online{h}-{key}")
        for row in rows.values():
            assert row["n"] == n and 0 <= row["success"] <= row["reach90"] <= n
            assert row["rate"] == row["success"] / n
        report[key] = dict(first=first, arms=rows)
        for arm, row in rows.items():
            print(
                key,
                arm,
                row["success"],
                round(row["mean_steps"], 3),
                row["regression"],
                round(100 * row["peak"], 3),
            )
    atomic_json(root / "results.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    collect(p.parse_args().root)
