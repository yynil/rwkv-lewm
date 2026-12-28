"""Reconstruct split and cases for a fresh checkout without earlier training runs."""

import json
from pathlib import Path

import numpy as np
from pair import atomic, writejson
from planning import make_tasks
from push_data import Push, RUN

ROOT = Path(__file__).resolve().parent


def prepare():
    d = Push()
    ref = json.loads((ROOT / "split.json").read_text())
    assert all(d.info[k] == v for k, v in ref.items()), "unexpected PushT split"
    RUN.mkdir(parents=True, exist_ok=True)
    config = RUN / "config.json"
    if config.exists():
        assert json.loads(config.read_text())["windows"] == d.info
    else:
        writejson(config, dict(windows=d.info))
    split = RUN / "split.npz"
    if split.exists():
        with np.load(split) as arrays:
            for key, value in d.episodes.items():
                np.testing.assert_array_equal(arrays[key], value)
    else:
        atomic(split, lambda f: np.savez(f, **d.episodes, family=d.family))
    cases = ROOT / "intact/results/pusht_cases.json"
    cases.parent.mkdir(parents=True, exist_ok=True)
    tasks = make_tasks(d)
    assert len(tasks) == 111 and len({row["family"] for row in tasks}) == 37
    if cases.exists():
        assert json.loads(cases.read_text()) == tasks
    else:
        writejson(cases, tasks)
    print("Split checked and simulator cases ready")


if __name__ == "__main__":
    prepare()
