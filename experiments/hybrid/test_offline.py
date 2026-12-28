"""Run a tiny held-out open-loop evaluation with actual PushT episode lengths and controls."""

from unittest.mock import patch

import hybrid_eval
import offline
import torch
import validation
from hybrid_models import ARMS, Model, ROOT
from pair import writejson
from push_data import Push


@torch.no_grad()
def test_offline():
    assert not torch.cuda.is_available()
    ds = Push()
    tasks = hybrid_eval.cases(ds)
    i = tasks[0]["index"]
    val = ds.splits["val"]
    val = val[ds.ids[val] == ds.ids[i]]
    lo, hi = val[0], val[0] + ds.remain[val[0]]
    assert hi - lo >= 61
    # Sparse stand-in for the frozen encoder lookup table. Never written as metrics.
    z = torch.randn(hi - lo, 192)

    class Lookup:
        def __getitem__(self, index):
            assert index.min() >= lo and index.max() < hi
            return z[index - lo]

    def read(x):
        return x[:, : ds.phys.shape[1] + 1]

    sizes = {}
    with (
        patch.object(validation, "gpu", torch.as_tensor),
        patch.object(offline, "gpu", torch.as_tensor),
    ):
        for arm in ARMS:
            m = Model(arm, "cpu").eval()
            for layer in m.dynamics.layers:
                mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
                mod[-1].weight.normal_(0, 0.01)
                mod[-1].bias.fill_(0.2)
            slide = validation.slide(m, ds, Lookup(), val, read)
            carry = validation.streaming(m, ds, Lookup(), val, read)
            for mode in ("carry", "slide", "reset"):
                rs = offline.rollout(m, ds, Lookup(), val, mode, read)
                assert rs["1"]["n"] == len(val)
                if mode != "reset":
                    other = carry if mode == "carry" else slide
                    assert abs(rs["1"]["mse"] - other["mse"]) < 1.0e-5
                for h in ("1", "3", "5", "10"):
                    assert sizes.setdefault(h, rs[h]["n"]) == rs[h]["n"]
            print(arm, sizes)
    writejson(ROOT / "results/offline_cpu.json", dict(modes=9, synthetic_latents=True, sizes=sizes))


if __name__ == "__main__":
    test_offline()
