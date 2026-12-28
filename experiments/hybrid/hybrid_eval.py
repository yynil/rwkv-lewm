"""Reuse the existing PushT split, controllers and bootstrap, with carry for all three arms."""

import copy
import time
from unittest.mock import patch

import evaluation as protocol
import numpy as np
import offline
import torch
from hybrid_models import ARMS, EPOCHS, RUN, Model
from metrics import moments, spectrum
from pair import atomic, writejson
from validation import (
    calibration,
    calibrate,
    encode,
    features,
    gpu,
    lookup,
    ridge,
    slide,
    streaming,
)
from windows import digest

read = protocol.read
cases = protocol.cases
control = protocol.control


def load(name, epoch=EPOCHS):
    m = Model(name, "cuda")
    weights = torch.load(RUN / f"cal-{epoch:02}-{name}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(weights, strict=True)
    return m.eval()


def contrasts():
    pairs = [
        ("Hybrid-carry", "RWKV-carry"),
        ("Hybrid-carry", "Full-carry"),
        ("RWKV-carry", "Full-carry"),
    ]
    return pairs + [(a + "-carry", a + "-" + b) for a in ARMS for b in ("slide", "reset")]


@torch.no_grad()
def validate(d, p, epoch):
    tr, ti = calibration(d)
    ii = np.flatnonzero(np.isin(d.ids, d.episodes["val"]))
    val = d.splits["val"]
    tasks = cases(d)
    for name, model in zip(ARMS, p.models, strict=True):
        weights = RUN / f"cal-{epoch:02}-{name}.pt"
        paths = {bn: RUN / f"val-{epoch:02}-{name}-{bn}.json" for bn in ("raw", "cal")}
        if not (weights.exists() and all(path.exists() for path in paths.values())):
            print(time.ctime(), "validation", epoch, name, flush=True)
            m = copy.deepcopy(model).eval()
            h = encode(m, d, ii)
            ht = encode(m, d, ti)
            hs = spectrum(moments(h))
            for bn, path in paths.items():
                if path.exists() and (bn == "raw" or weights.exists()):
                    continue
                if bn == "cal":
                    # Same fixed 8192 train-only windows as intact4, incl. prediction-head BN.
                    calibrate(m, d, tr, ht)
                z = lookup(m, d, h, ii)
                reader = ridge(m.projector(ht), features(d, ti))
                row = dict(
                    epoch=epoch,
                    arm=name,
                    bn=bn,
                    train_probe_hash=digest(tr),
                    calibration_windows=len(tr),
                    H=hs,
                    Z=spectrum(moments(z[gpu(ii)])),
                    slide=slide(m, d, z, val, reader),
                    carry=streaming(m, d, z, val, reader),
                )
                assert row["slide"]["n"] == row["carry"]["n"] == len(val) == 396021
                writejson(path, row)
                print(time.ctime(), path.name, row["carry"])
                if bn == "cal":
                    atomic(weights, lambda f: torch.save(m.state_dict(), f))
                del z
            del m, h, ht
        path = RUN / f"direct-{epoch:02}-{name}.json"
        if not path.exists():
            m = load(name, epoch)
            rows = []
            for j in range(0, len(tasks), 16):
                rows += control(m, "carry", d, tasks[j : j + 16], "direct", 4001 + j)["rows"]
            writejson(path, dict(mode="carry", means=protocol.means(rows), rows=rows))
            del m


def final(d):
    # Matrix probes apply only to RWKV state. Hybrid's final RWKV is layer 7.
    project = offline.project_state
    fit = offline.probe_fit

    def matrix(state):
        return project(tuple(layer for layer in state if len(layer) == 3))

    def probe(m, *args):
        return fit(m, *args) if m.dynamics.rwkv else None

    # These overrides live only inside the new experiment process.
    with (
        patch.multiple(protocol, ARMS=ARMS, RUN=RUN, load=load, contrasts=contrasts),
        patch.multiple(
            offline,
            project_state=matrix,
            probe_fit=probe,
            modes=lambda m: ("carry", "slide", "reset"),
        ),
    ):
        protocol.final(d)
    result = read(RUN / "controllers.json")
    assert result["n"] == 111 and len(result["means"]) == 18 and len(result["paired"]) == 27
