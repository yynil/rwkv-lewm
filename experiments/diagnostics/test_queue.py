"""Synthetic handoff fixtures. No writes to the predecessor or GPU access."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import gate


def test_handoff():
    with tempfile.TemporaryDirectory() as z:
        old = Path(z)

        def put(k, v):
            (old / k).write_text(json.dumps(v))

        active = "ActiveState=active\nResult=success\nLoadState=loaded"
        ok = active.replace("active", "inactive")

        def check(state=ok, apps="", load="0", free="23000"):
            with patch.object(gate, "command", side_effect=[state, apps, load, free]):
                return gate.ready(old)

        assert check(active) and check() and check(ok.replace("success", "failed"))
        put("train_complete.json", dict(steps=1170, epochs=10))
        put("epoch-10.pt", 1)
        keys = {}
        for a in gate.ARMS:
            put(f"cal-10-{a}.pt", 1)
            for b in ["raw", "cal"]:
                put(
                    f"val-10-{a}-{b}.json",
                    dict(
                        epoch=10,
                        arm=a,
                        bn=b,
                        calibration_windows=8192,
                        slide={"n": 396021},
                        carry={"n": 396021},
                    ),
                )
            put(f"direct-10-{a}.json", dict(rows=[{}] * 111))
            for m in ["slide", "carry", "reset"]:
                key = a + "-" + m
                for c in ["direct", "cem"]:
                    keys[c + "/" + key] = 1
                put(
                    f"offline-{key}.json",
                    {
                        h: dict(n=n)
                        for h, n in zip(
                            ("1", "3", "5", "10"), (396021, 373599, 336229, 242804), strict=True
                        )
                    },
                )
        assert check()
        put("paired-offline.json", {i: 1 for i in range(9)})
        put("curves.png", 1)
        result = dict(n=111, means=keys, paired={i: 1 for i in range(27)})
        put("controllers.json", result)
        assert check()
        put("complete.json", dict(**result, epochs=10))
        assert check(apps="901, python, 300") and check(free="14000") and check(active)
        assert check(load="80") and check() is None
        desk = "/usr/share/rustdesk/rustdesk"
        with patch("os.readlink", return_value=desk):
            assert check(apps="901, " + desk + ", 667") is None
            assert check(apps="901, " + desk + ", 1100")
        (old / "val-10-RWKV-cal.json").unlink()
        assert check()
    print("queue guards passed")


if __name__ == "__main__":
    test_handoff()
