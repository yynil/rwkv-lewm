"""Isolated CPU acceptance. Temporary reports are never formal results."""

import os
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import torch
import extrapolate as ex
from pair import writejson
from push_data import Push
from long_paths import DATA, ROOT


@torch.no_grad()
def test():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    d = Push()
    manifest = ex.read(DATA / "manifest.json")
    family, actions, physical = ex.bank(d, manifest, DATA)
    assert len(family) == 111 and len(np.unique(family)) == 37
    ix = [0, 3]
    u = ex.tensor(actions[ix], "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for arm in ex.ARMS:
            w = ex.WHOLE / f"cal-10-{arm}.pt"
            m = ex.f.load_model(w, arm, "cpu")
            read, current, _ = ex.train_readers(m, d, "cpu", True)
            z = ex.encode_bank(m, "cpu", [manifest[i] for i in ix], DATA)
            assert z.shape == (2, 257, 192)
            state = ex.f.fingerprint(m)
            a = ex.autoregressive(m, z[:, 0], u[:, :5])
            o = ex.teacher(m, z[:, :5], u[:, :5])
            assert torch.equal(a[:, 0], o["observed"][:, 0])
            changed = z[:, :5].clone()
            changed[:, 3:] += 10
            t = ex.teacher(m, changed, u[:, :5])
            assert torch.equal(o["observed"][:, :3], t["observed"][:, :3])
            assert not torch.equal(o["observed"][:, 3:], t["observed"][:, 3:])
            assert torch.equal(a, ex.autoregressive(m, changed[:, 0], u[:, :5]))
            vals = ex.measure(m, z, u, physical[ix], read, current)
            assert ex.f.fingerprint(m) == state
            np.testing.assert_array_equal(
                vals["same_end__block_px"][:, -1], vals["observed__block_px"][:, -1]
            )
            np.testing.assert_array_equal(
                vals["tracking__block_px"][:, 0], vals["tracking_reset__block_px"][:, 0]
            )
            assert vals["free__block_px"].shape == (2, 256)
            print(arm, "256-step test passed", flush=True)
            for cap in ("8", "16", "whole"):
                tag = f"{cap}-{arm}"
                np.savez(
                    out / (tag + ".npz"),
                    family=family,
                    **{k: np.repeat(v[:1], 111, 0) for k, v in vals.items()},
                )
                writejson(
                    out / (tag + ".json"),
                    dict(probe_train="fixture", spec=dict(paths="fixture", cap=cap, arm=arm)),
                )
        subprocess.run(
            [
                ROOT.parent / ".plotenv/bin/python",
                "-B",
                "-c",
                "from pathlib import Path; import length_report,sys; length_report.main(Path(sys.argv[1]))",
                out,
            ],
            check=True,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        assert (out / "paired.csv").stat().st_size > 0
        print("plot and paired bootstrap passed")


if __name__ == "__main__":
    test()
