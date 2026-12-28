"""Only synthetic predecessor files. Do not query or initialize a GPU."""

import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import gate


def test_queue():
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp)

        def put(key, x):
            (old / key).write_text(json.dumps(x))

        def check(state="inactive", result="success", why=None):
            props = f"ActiveState={state}\nResult={result}\nLoadState=loaded"
            with (
                patch.object(gate, "command", return_value=props),
                patch.object(gate, "upstream_ready", return_value=why) as upstream,
            ):
                reason = gate.ready(old)
                if state != "inactive" or result != "success":
                    assert not upstream.called
                return reason

        assert check()
        common = dict(device="cuda", epoch=10, small=False)
        put("spec.json", dict(**common, config=dict(arms=gate.ARMS), split=dict(val=dict(n=24139))))
        digest = hashlib.sha256((old / "spec.json").read_bytes()).hexdigest()
        final = dict(**common, arms=gate.ARMS, spec=digest)
        put("complete.json", final)
        put("progress.json", dict(stage="complete"))
        for a in gate.ARMS:
            put(f"done-{a}.json", dict(state_sha256="abc"))
            panel = dict(carry=dict(block_px=[1] * 29))
            put(
                f"scores-{a}.json",
                dict(families=list(range(29)), counts=[24139], history=panel, future=panel),
            )
            put(f"transfer-{a}.json", dict(val=dict(n=1862), by_episode=dict(carry=[1] * 1862)))
        for name in ("curves.png", "controls.png", "paired.csv"):
            assert check()
            put(name, 1)
        assert check("active") and check("failed", "exit-code") and check(why="GPU busy")
        assert check() is None
        for key, value in [("small", True), ("device", "cpu"), ("epoch", 8), ("spec", "stale")]:
            put("complete.json", {**final, key: value})
            assert check()
        put("complete.json", final)
        (old / "transfer-Hybrid.json").unlink()
        assert check()
    print("diagnostic handoff checks passed")


if __name__ == "__main__":
    test_queue()
