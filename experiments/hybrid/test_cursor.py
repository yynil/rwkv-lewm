import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import experiment as ex
import numpy as np
import torch
from pair import writejson


class Mock:
    models = []
    spec = {}

    def save(self, path, cursor):
        writejson(path, cursor)

    def restore(self, path):
        return json.loads(path.read_text())

    def step(self, raw, check, initial):
        return {"arm": {"pred": 0.0}}


def test_cursor():
    with tempfile.TemporaryDirectory() as z:
        root = Path(z)
        val = []

        def validate(ds, p, e):
            val.append(e)
            if len(val) == 1:
                raise InterruptedError()

        def loader(ds, ids, skip):
            for i in range(skip, 117):
                yield SimpleNamespace(ids=np.array([i]), counts=(1, 1), pixels=[1, 1], actions=[1])

        ds = SimpleNamespace(episodes={"train": np.arange(14948)})
        with (
            patch.multiple(
                ex,
                RUN=root,
                loader=loader,
                EPOCHS=2,
                plot=lambda: None,
                print=lambda *args: None,
                create=True,
            ),
            patch.object(ex.evaluation, "validate", validate),
            patch.object(
                torch.random, "fork_rng", lambda devices: __import__("contextlib").nullcontext()
            ),
        ):
            try:
                ex.training(ds, Mock())
            except InterruptedError:
                pass
            assert Mock().restore(root / "last.pt")["next_batch"] == 117
            ex.training(ds, Mock())
            assert val == [1, 1, 2]
            assert Mock().restore(root / "train_complete.json")["steps"] == 234
            assert [
                json.loads(x)["step"] for x in (root / "train.jsonl").read_text().splitlines()
            ] == list(range(1, 235))
    print("epoch crash recovery passed")


if __name__ == "__main__":
    test_cursor()
