"""Real CPU-only controller and probe smoke. Identical test weights, disposable outputs."""

import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import torch
import evaluate_abc as ev
import probes_abc as probes
from arms_abc import ARMS, signature
from hybrid_models import RUN as PRIOR
from pair import writejson
from push_data import Push
import frozen


@torch.no_grad()
def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    d = Push()
    tasks = ev.cases(d)[:2]
    src = PRIOR / "cal-08-Hybrid.pt"

    def tiny(*args):
        return ev.protocol.control(*args, ns=4, iters=1, elite=2, turns=10)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        m = frozen.load_model(src, "Hybrid", "cpu")
        for a in ARMS:
            (root / f"cal-08-{a}.pt").symlink_to(src)
            writejson(root / f"offline-{a}-carry.json", {})
        with (
            patch.multiple(ev, RUN=root, control=tiny, cases=lambda d: tasks, load=lambda a: m),
            patch.object(ev.plan, "gpu", torch.as_tensor),
            patch.object(ev.offline, "main", lambda: None),
            patch.object(ev.protocol, "paired_offline", lambda: None),
        ):
            ev.final(d)
            summary = ev.read(root / "controllers.json")
            assert summary["n"] == 2 and len(summary["paired"]) == 9
            assert not any(
                k in summary["means"] for k in ("direct/A-carry", "shifted_direct/A-carry")
            )
            assert summary["means"]["direct/B-carry"] == summary["means"]["direct/C-carry"]
            ev.final(d)
            assert summary == ev.read(root / "controllers.json")
        cfg = ev.read(PRIOR / "config.json")
        cfg.update(arms=list(ARMS), code=signature())
        writejson(root / "config.json", cfg)
        with patch.object(probes, "OLD", root):
            probes.run(root / "frozen", "cpu", 8, True)
        assert ev.read(root / "frozen/complete.json")["small"]
        print("paired controller, reload and frozen diagnostics smoke passed")


if __name__ == "__main__":
    main()
