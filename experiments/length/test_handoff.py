"""Fixture-only scheduler acceptance. No ML imports, launches, SSH, or predecessor writes."""

import tempfile
import hashlib
from pathlib import Path
from unittest.mock import patch
import handoff as h


def test():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        old = root / "abc"
        (old / "frozen").mkdir(parents=True)
        (root / "paths").mkdir()

        def put(name, value):
            h.write(old / name, value)

        active = "LoadState=loaded\nActiveState=active\nResult=success"
        success = active.replace("=active", "=inactive")

        def check(state=success):
            with (
                patch.object(h, "call", return_value=state),
                patch.object(h, "RUN", root),
                patch.object(h.importlib.util, "module_from_spec") as module,
            ):
                module.return_value.ready.return_value = None
                with patch.object(h.importlib.util, "spec_from_file_location"):
                    return h.predecessor(old)

        assert check() and check(active) and check(success.replace("success", "failed"))
        put("train_complete.json", dict(epochs=10, steps=1170))
        control = dict(n=111, means=list(range(7)), paired=list(range(9)))
        put("complete.json", dict(epochs=10, **control))
        put("controllers.json", control)
        put("paired-offline.json", [1, 2, 3])
        put("last.pt", 1)
        put("curves.png", 1)
        put("frozen/spec.json", {})
        for k in ("controls.png", "curves.png", "paired.csv"):
            put("frozen/" + k, 1)
        for a in "ABC":
            put("frozen/done-" + a + ".json", dict(state_sha256="x"))
            put(f"val-10-{a}-cal.json", dict(carry=dict(n=396021)))
        h.write(root / "paths/manifest.json", [1] * 111)
        final = dict(
            small=False,
            device="cuda",
            arms=list("ABC"),
            epoch=10,
            spec=hashlib.sha256((old / "frozen/spec.json").read_bytes()).hexdigest(),
        )
        for k, v in [("small", True), ("device", "cpu"), ("epoch", 8), ("spec", "changed")]:
            put("frozen/complete.json", {**final, k: v})
            assert check()
        put("frozen/complete.json", final)
        assert check() is None and check(active)
        with (
            patch.object(h, "RUN", root),
            patch.object(
                h, "remote", side_effect=["GPU0 busy", "1", "launched", "running", "no", "finished"]
            ) as ssh,
            patch.object(h, "call") as cp,
            patch.object(h, "sync") as sync,
        ):
            assert h.remote_tick() == "GPU0 busy" and not cp.called
            assert (
                h.remote_tick() == "launched"
                and h.read(root / "remote-assigned.json")["launches"] == 1
            )
            assert h.remote_tick() == "running" and cp.call_count == 1
            assert h.remote_tick() == "synced"
            sync.assert_called_once_with(True)
            assert "worker.py 16" in ssh.call_args_list[2].args[0]
        print("handoff, busy device, launch, deduplication and sync passed")


if __name__ == "__main__":
    test()
