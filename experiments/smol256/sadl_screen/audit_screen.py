"""Fail closed on incomplete baselines, wrong seeds, changed windows or stale receipts."""
import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare256 import ARMS, STEPS, check_execution, digest, load_world, match, read

SEED = 1000
PLAN = (("full", "0.03"), ("full", "0.10"), ("hybrid", "0.03"), ("hybrid", "0.10"))
BASES = [(a, s) for a in ARMS for s in (1000, 2000)]
HORIZONS = (1, 4, 8, 16, 32, 64, 128, 256, 512)


def run_dir(root, arm, label):
    assert arm in ARMS and (label == "0.01" or (arm, label) in PLAN)
    parent = root if label == "0.01" else root / "sadl_screen" / label
    return parent / arm / "runs" / str(SEED)


def check_first(row, ref):
    # Only quantities upstream of the first gradient and optimizer step.
    for k in ("pred", "sig", "action_loss", "ar64", "H_energy", "Z_energy",
              "persistence", "supply", "demand", "sadl_raw"):
        assert math.isclose(row[k], ref[k], rel_tol=1e-6, abs_tol=1e-7), (k, row[k], ref[k])


def validation(path, epoch, bn):
    v = read(path / f"val-{epoch:02}-{bn}.json")
    assert (v["epoch"], v["bn"], v["n"]) == (epoch, bn, 111*512)
    for site in ("H", "Z"):
        s = v[site]
        assert s["samples"] == 111*513 and len(s["eigenvalues"]) == 192
        assert all(math.isfinite(s[k]) for k in ("erank_cov","erank_svd","energy","top1","top10"))
        assert all(math.isfinite(x) for x in s["eigenvalues"])
    for key in ("observed", "shuffled", "persistence", "free", "free_shuffled", "static"):
        for stat in ["mean", "late"] + [f"t{j}" for j in HORIZONS]:
            x = v["errors"][key][stat]
            assert math.isfinite(x) and x >= 0
    return v


def final(path, cfg, rows, weights):
    done = read(path / "world-done.json")
    assert done["steps"] == len(rows) == STEPS and done["config"] == cfg
    expected = [(epoch, j, length) for epoch, length in enumerate(cfg["stages"], 1)
                for j in range(1, 3072//length + 1)]
    assert [(r["epoch"], r["batch"], r["length"]) for r in rows] == expected
    for epoch in range(1, 11):
        for bn in ("raw", "cal"):
            validation(path, epoch, bn)
            if weights:
                assert (path/f"errors-{epoch:02}-{bn}.pt").stat().st_size > 0
    if weights:
        import torch
        assert digest(path / "cal-10.pt") == done["cal"]
        ck = torch.load(path/"world-last.pt", map_location="cpu", mmap=True, weights_only=True)
        assert ck["step"] == STEPS and ck["spec"] == cfg and ck["rows"] == rows
        assert all(k in ck for k in ("model", "opt", "sig_rng", "gpu", "rng"))


def gate(root, weights):
    assert __debug__
    if not all((root/a/"runs"/str(s)/"world-done.json").is_file() for a, s in BASES):
        return False
    records = {}
    for arm, seed in BASES:
        path = root / arm / "runs" / str(seed)
        cfg, rows = load_world(path.parent, arm, seed, 256)
        assert cfg["sadl"] == .01 and cfg["sig"] == .015 and cfg["batch"] == 128
        assert cfg["stages"] == [64]*3+[128]*3+[256]*4
        final(path, cfg, rows, weights)
        records[arm, seed] = (cfg, rows)
    for seed in (1000, 2000):
        assert match(records["full",seed], records["hybrid",seed]) == STEPS
    return True


def verify_trial(root, arm, label, weights=False):
    path = run_dir(root, arm, label)
    if not (path/"world.json").is_file():
        return False
    base = read(run_dir(root, arm, "0.01")/"world.json")
    rec = read(path/"world.json")
    cfg, rows = rec["spec"], rec["rows"]
    assert len(rows) == rec["step"] <= STEPS and base["step"] == STEPS
    assert cfg == dict(base["spec"], sadl=float(label), sweep_sha=digest(Path(__file__).with_name("screen.py")),
                       io_sha=digest(ROOT/"overlap256.py"))
    init = read(path/"init.json")
    assert init["arm"] == arm and init["seed"] == SEED and len(init["fingerprint"]) == 64
    for a, other in PLAN:
        peer = run_dir(root, a, other)/"init.json"
        if arm == a and peer.exists():
            assert read(peer) == init
    check_execution(cfg, rows)
    for i, row in enumerate(rows):
        ref = base["rows"][i]
        assert all(row[k] == ref[k] for k in ("ids","anchor","epoch","step","length","batch"))
        assert row["active_visual"] == 197 and all(math.isfinite(x) for x in row.values() if isinstance(x,float))
        if i == 0:
            check_first(row, ref)
        if row["batch"] == 1 or i == 9:
            assert row["changed_visual"] == 197 and row["target_grad"] > 0 and row["sadl_h_grad"] >= 0
        assert abs(row["sadl"]-float(label)*row["sadl_raw"]) < 1e-6
        assert abs(row["loss"]-row["pred"]-.015*row["sig"]-row["action_loss"]
                   -row["sadl"]-row["aux"]) < 1e-5
    if not (path/"world-done.json").is_file():
        return False
    final(path, cfg, rows, weights)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    p.add_argument("--weights", action="store_true")
    args = p.parse_args()
    ready = gate(ROOT, args.weights)
    if args.wait:
        sys.exit(0 if ready else 10)
    completed = []
    for arm, label in PLAN:
        directory = run_dir(ROOT, arm, label)
        finished = verify_trial(ROOT, arm, label, args.weights)
        completed.append(finished)
        path = directory/"world.json"
        print(arm, label, read(path)["step"] if path.exists() else 0, "done" if finished else "pending")
    print("complete" if ready and all(completed) else "screen active" if ready else "awaiting four baselines")
