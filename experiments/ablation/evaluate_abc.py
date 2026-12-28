"""Reuse the existing PushT split, controllers and bootstrap, with carry for all three arms."""

import copy
import time
from unittest.mock import patch

import evaluation as protocol
import numpy as np
import offline
import torch
from arms_abc import ARMS, EPOCHS, RUN
from hybrid_models import Model
from evaluation import plan, paired, means
from engine import pixels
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
    m = Model("Hybrid", "cuda")
    weights = torch.load(RUN / f"cal-{epoch:02}-{name}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(weights, strict=True)
    return m.eval()


def contrasts():
    return [("C-carry", "B-carry"), ("B-carry", "A-carry"), ("C-carry", "A-carry")]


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
        if name == "A":
            continue
        path = RUN / f"direct-{epoch:02}-{name}.json"
        if not path.exists():
            m = load(name, epoch)
            rows = []
            for j in range(0, len(tasks), 16):
                rows += control(m, "carry", d, tasks[j : j + 16], "direct", 4001 + j)["rows"]
            writejson(path, dict(mode="carry", means=protocol.means(rows), rows=rows))
            del m

    for bn in ("cal", "raw"):
        x, y = [read(RUN / f"val-{epoch:02}-{a}-{bn}.json") for a in ("A", "C")]
        assert {**x, "arm": "C"} == y


def shifted_pixels(raw, device):
    # Identical, fixed illumination shift for goal, context and live observations.
    gains = raw.new_tensor([0.75, 0.85, 0.95], dtype=torch.float32)
    return pixels((raw.float() * gains).round().to(raw.dtype), device)


def final(d):
    # Reuse full-validation rollout scoring for all three models.
    with patch.multiple(
        offline,
        RUN=RUN,
        ARMS=ARMS,
        load=load,
        modes=lambda m: ("carry",),
        probe_fit=lambda *args: None,
    ):
        offline.main()
    with patch.multiple(protocol, RUN=RUN, contrasts=contrasts):
        protocol.paired_offline()
    assert read(RUN / "offline-A-carry.json") == read(RUN / "offline-C-carry.json")
    tasks = cases(d)
    root = RUN / "controllers"
    root.mkdir(exist_ok=True)
    writejson(root / "tasks.json", tasks)
    path = root / "ranking.npz"
    if not path.exists():
        u, true = plan.diagnostic(d, tasks)
        atomic(path, lambda f: np.savez(f, u=u, true=true))
    with np.load(path) as data:
        u, true = data["u"], data["true"]
    results, shared = {}, {}
    for controller in ["direct", "cem", "shifted_direct"]:
        for a in ARMS if controller == "cem" else ARMS[1:]:
            m = load(a)
            for mode in ("carry",):
                key = controller + "/" + a + "-" + mode
                rows = results[key] = []
                for j in range(0, len(tasks), 4):
                    path = root / f"{controller}-{a}-{mode}-{j:03}.json"
                    if not path.exists():
                        rank = (
                            (u[j : j + 4], true[j : j + 4]) if controller == "cem" else (None, None)
                        )
                        shifted = controller == "shifted_direct"
                        with patch.object(
                            protocol, "pixels", shifted_pixels if shifted else pixels
                        ):
                            writejson(
                                path,
                                control(
                                    m,
                                    mode,
                                    d,
                                    tasks[j : j + 4],
                                    "direct" if shifted else controller,
                                    4001 + j,
                                    *rank,
                                ),
                            )
                    out = read(path)
                    if controller == "cem":
                        assert len(out["noise"]) == 10 and all(out["noise"])
                        assert shared.setdefault(j, out["noise"]) == out["noise"]
                    rows += out["rows"]
                assert [r["index"] for r in rows] == [t["index"] for t in tasks]
                print(key, means(rows))
            del m
    assert results["cem/A-carry"] == results["cem/C-carry"]
    pairs = [("cem/" + a, "cem/" + b) for a, b in contrasts()]
    pairs += [("direct/C-carry", "direct/B-carry")]
    pairs += [("cem/" + a + "-carry", "direct/" + a + "-carry") for a in ("B", "C")]
    pairs += [("shifted_direct/C-carry", "shifted_direct/B-carry")]
    pairs += [("shifted_direct/" + a + "-carry", "direct/" + a + "-carry") for a in ("B", "C")]
    assert len(results) == 7 and len(pairs) == 9
    writejson(
        RUN / "controllers.json",
        dict(
            n=len(tasks),
            means={k: means(v) for k, v in results.items()},
            paired=paired(results, pairs),
        ),
    )
