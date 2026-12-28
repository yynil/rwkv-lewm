"""No CUDA. Test reference math, whole-bank integrity, real images and control transitions."""

import os
from unittest.mock import patch
import numpy as np
import torch
import assess
import gate_long as gate
import run_long
from curriculum import ROOT, BANK, hm
from bank import sha
from pair import writejson
from checks_long import check_model, sig_check, schedule_check
from smoke import real


def check_wait():
    with (patch.object(gate, "PARALLEL", True),
          patch.object(gate, "length", side_effect=AssertionError("independent host")),
          patch.object(gate, "v2", return_value="V2 running"),
          patch.object(gate, "independent_gpu", side_effect=AssertionError("premature query"))):
        assert "V2 running" in gate.ready()
    with patch.object(gate, "query", return_value="1234"):
        assert gate.independent_gpu() == "GPU3 occupied"
    with patch.object(gate, "query", side_effect=["", "NVIDIA GeForce RTX 4090,GPU-test,22400,4"]):
        assert gate.independent_gpu() is None
    for length, v2 in [("training", None), (None, "V2 running")]:
        with (
            patch.object(gate, "length", return_value=length),
            patch.object(gate, "v2", return_value=v2),
            patch.object(gate, "idle", side_effect=AssertionError("queried GPU while waiting")),
        ):
            assert (length or v2) in gate.ready()


def check_data(d, manifests):
    train, test = manifests["train"], manifests["test"]
    assert len(train) == 1536 and len(test) == 111
    assert len(set(r["family"] for r in train)) == 148
    assert len(set(r["family"] for r in test)) == 37
    assert len(assess.control.cases(d)) == 111
    max_drift = 0.0
    for k, rows in manifests.items():
        for row in [rows[0], rows[-1]]:
            import bank

            p = bank.simulate(d, row, row["attempt"], False)
            with np.load(BANK / k / row["file"]) as r:
                assert all(np.array_equal(p[t], r[t]) for t in ("contacts", "actions"))
                # Cross-host physics roundoff only. All original bank files stay hash-checked.
                np.testing.assert_allclose(p["phys"], r["phys"], rtol=0, atol=1e-10, equal_nan=False)
                max_drift = max(max_drift, float(np.abs(p["phys"] - r["phys"]).max()))
    print("Maximum absolute state difference in replay", max_drift)
    m = hm.Model("Hybrid", "cpu").eval()
    for mode in ("carry", "reset"):
        out = assess.distant_batch(d, m, test[:2], mode, dev="cpu", limit=3)
        assert len(out) == 2 and all(0 < o["steps"] <= 15 for o in out)
    print("Closed-loop environment and both state modes OK")


def main():
    assert __debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    start = gate.source()
    with patch.object(gate, "MIRROR", ROOT / "runs/no-assignment-test"), patch.object(gate, "PARALLEL", False):
        check_wait()
    with patch.object(gate, "MIRROR", ROOT / "runs/bank/complete.json"):
        assert "remote assignment" in gate.ready()
    schedule_check()
    sig_check()
    gate.plot("test_report.py")
    d = run_long.Push()
    manifests = run_long.verify(d)
    check_data(d, manifests)
    result = {}
    for arm in hm.ARMS:
        result[arm] = check_model(arm)
        print(arm, result[arm], flush=True)
    rows = real("cpu", 2, 64, 0)
    assert all(o["target_grad"] > 0 for o in rows.values())
    assert start == gate.source()
    writejson(
        ROOT / "results/cpu.json",
        dict(code=start, bank=sha(BANK / "complete.json"), parity=result, rows=rows),
    )
    print("CPU acceptance passed")


if __name__ == "__main__":
    main()
