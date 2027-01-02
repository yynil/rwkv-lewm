"""Check the two initializations and compare their aggregate results without retraining."""

import argparse
from pathlib import Path
import json
import torch
import numpy as np
import tempfile
from bank import sha, LENGTH, atomic_json, build
from fit import ContactWorld, data


def verify_start(parent):
    def init(path):
        torch.manual_seed(5316)
        net = ContactWorld(path)
        return net, torch.get_rng_state(), torch.cuda.get_rng_state()

    warm, c, g = init(parent)
    cold, c2, g2 = init(None)
    assert torch.equal(c, c2) and torch.equal(g, g2)
    for name in ["state", "act", "pose", "decode", "prefix", "dynamics"]:
        a = getattr(warm, name).state_dict()
        b = getattr(cold, name).state_dict()
        assert a.keys() == b.keys()
        same = all(torch.equal(a[k], b[k]) for k in a)
        assert same == (name in ("state", "act", "pose", "decode"))
    return warm, cold


def readout(path):
    return torch.load(
        path / "last.pt", map_location="cpu", mmap=True, weights_only=True
    )


def validate(base, other, parent):
    warm = readout(base)
    cold = readout(other)
    assert warm["cfg"]["parent"] == sha(parent) and cold["cfg"]["parent"] is None
    assert dict(warm["cfg"], parent=None) == cold["cfg"]
    for k in ("train", "val"):
        assert sha(base / f"{k}.npz") == sha(other / f"{k}.npz") == warm["cfg"][k]
    assert torch.equal(warm["cuda"], cold["cuda"])
    assert torch.equal(warm["rng"], cold["rng"])
    assert warm["history"][-1]["step"] == cold["history"][-1]["step"] == 3543
    assert [int(s["step"]) for s in warm["optimizer"]["state"].values()] == [
        int(s["step"]) for s in cold["optimizer"]["state"].values()
    ]
    return warm, cold


@torch.no_grad()
def swap_check(root, orig, warm, cold, groups):
    # Keep fitted contact adapters. The two module substitutions measure
    # compatibility after fitting, not the causal effect of pretraining.
    x, a, y = data(root, "val")
    old = orig.cuda().eval()

    def load(ck):
        net = ContactWorld()
        net.load_state_dict(ck["model"], strict=True)
        return net.cuda().eval()

    tuned = load(warm)
    scratch = load(cold)
    rows = {}
    by_window = {}
    for key, adapter, dyn, prefix in [
        ("transfer", tuned, tuned, tuned),
        ("scratch", scratch, scratch, scratch),
        ("revert_dynamics", tuned, old, tuned),
        ("revert_prefix", tuned, tuned, old),
        ("revert_both", tuned, old, old),
    ]:
        outs = []
        for xs, acs in zip(x.split(512), a.split(512)):
            z = adapter.state(xs)
            q = adapter.act(acs)
            hs, _ = dyn.dynamics(z[:, :3].contiguous(), cond=q[:, :3].contiguous())
            pred = prefix.prefix(z[:, 3], hs[:, -1], q[:, 3:])
            outs.append(adapter.decode(pred).float() * adapter.scale)
        diff = torch.cat(outs) - y
        xy = diff[:, :, :2].norm(dim=-1)
        ang = diff[:, :, 2].abs() * 180 / (np.pi * LENGTH)
        rows[key] = dict(
            mean_xy=xy.mean(0).tolist(),
            mean_deg=ang.mean(0).tolist(),
            p95_xy=torch.quantile(xy, 0.95, dim=0).tolist(),
            p95_deg=torch.quantile(ang, 0.95, dim=0).tolist(),
        )
        if key in ("transfer", "scratch"):
            by_window[key] = (
                torch.stack((xy[:, -1], ang[:, -1]), dim=1).cpu().double().numpy()
            )
            ck = warm if key == "transfer" else cold
            for field in ("mean_xy", "mean_deg"):
                np.testing.assert_allclose(
                    rows[key][field],
                    ck["history"][-1]["val"]["correct"][field],
                    rtol=1e-5,
                    atol=1e-6,
                )
    delta = by_window["scratch"] - by_window["transfer"]
    assert len(delta) == len(groups)
    _, idx = np.unique(groups, return_inverse=True)
    count = np.bincount(idx)
    assert len(count) == 154
    sums = np.stack([np.bincount(idx, weights=v) for v in delta.T], axis=-1)
    draw = np.random.default_rng(8137).integers(0, len(count), (10000, len(count)))
    diff = sums[draw].sum(axis=1) / count[draw].sum(axis=1)[:, None]
    rows["last_step_scratch_minus_transfer_xy_deg"] = dict(
        mean=delta.mean(0).tolist(),
        n_resets=len(count),
        cluster_bootstrap_95=np.quantile(diff, [0.025, 0.975], axis=0).tolist(),
    )
    return rows


def main(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    orig, _ = verify_start(args.parent)
    print("Verified matching starting adapters and RNG states", flush=True)
    warm, cold = validate(args.base, args.other, args.parent)
    groups = []
    with tempfile.TemporaryDirectory(dir=args.other) as temp:
        build(args.archive, Path(temp), validation_groups=groups)
        for key in ("train", "val"):
            with (
                np.load(Path(temp) / f"{key}.npz") as new,
                np.load(args.base / f"{key}.npz") as old,
            ):
                for k in ["x", "a", "y"]:
                    np.testing.assert_array_equal(new[k], old[k])
    pairs = swap_check(args.base, orig, warm, cold, groups)
    print("Replayed", pairs, flush=True)

    def summaries(root, ck):
        def get(name):
            return json.loads((root / (name + ".json")).read_text())

        assert get("query")["responses"] == sha(root / "responses.npy")
        assert get("query")["step"] == ck["history"][-1]["step"]
        out = dict(epoch_metrics=ck["history"], probes=get("counterfactual"))
        out["cached"] = {key: get(key)["learned"] for key in ("fixed", "held", "fresh")}
        out["online"] = {
            key: get("online4-" + key)
            for key in ("fixed", "held", "fresh", "blank", "moved")
        }
        for panel, r in out["online"].items():
            assert (
                r["n"] == (100 if panel in ("fixed", "held") else 1000)
                and r["horizons"] == 4
            )
        return out

    atomic_json(
        args.other / "initialization.json",
        dict(
            seed=5316,
            steps=3543,
            transfer=summaries(args.base, warm),
            scratch=summaries(args.other, cold),
            validation=pairs,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "other", "parent", "archive"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
