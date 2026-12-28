"""Training child only. The scheduler supplies the dependency receipt and a free device."""

import os
import sys
import json
import fcntl
from pathlib import Path
from unittest.mock import patch


def main(cap):
    from handoff import idle, valid_receipt

    root = Path(__file__).resolve().parent
    receipt = json.loads((root / "results/release.json").read_text())
    assert valid_receipt(receipt) and __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    with (root / "logs/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = root / f"runs/cap{cap}"
        if (dest / "complete.json").exists():
            return
        assert idle() is None
        import torch
        import experiment as ex
        from hybrid_models import signature, ARMS
        from length_models import Three, code
        from accept_length import run
        from pair import writejson
        from push_data import Push

        torch.set_num_threads(1)
        assert code() == receipt["code"]
        test = root / f"results/cuda-{cap}.json"
        spec = json.loads(test.read_text())["spec"] if test.is_file() else {}
        if (
            spec.get("code") != signature()
            or spec.get("length_code") != code()
            or spec.get("gpu") != torch.cuda.get_device_name()
        ):
            run("cuda", cap)
        d = Push()
        assert d.info == receipt["data"]
        dest.mkdir(parents=True, exist_ok=True)
        with (
            patch.multiple(ex, RUN=dest, plot=lambda: None),
            patch.object(ex.evaluation, "RUN", dest),
        ):
            ex.training(d, Three(d, "cuda", cap))
        for arm in ARMS:
            for bn in ("raw", "cal"):
                v = ex.evaluation.read(dest / f"val-10-{arm}-{bn}.json")
                assert v["carry"]["n"] == v["slide"]["n"] == 396021
            assert (dest / f"cal-10-{arm}.pt").stat().st_size > 0
        writejson(
            dest / "complete.json",
            dict(cap=cap, steps=1170, epochs=10, gpu=torch.cuda.get_device_name(), code=code()),
        )


if __name__ == "__main__":
    main(int(sys.argv[1]))
