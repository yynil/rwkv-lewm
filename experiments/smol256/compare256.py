"""Read-only paired PushT audit. Only aggregates leave the training workspace."""
import json
import math
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "smol_full"))
from receipts import CONDITIONS, SEEDS, check_test, digest, read

ARMS = {"full": "FFFFFFFF", "hybrid": "RRRLRRRL"}
STAGES = ("sft", "rl")
STEPS = 264
SWITCH = 10
PROFILE = {"visual_switch", "initial_chunk", "fixed_position_ids", "execution_sha"}


def check_execution(cfg, rows):
    if "visual_switch" in cfg:
        assert cfg["image_size"] == 256 and cfg["visual_switch"] == SWITCH
        assert cfg["initial_chunk"] == 16 and cfg["visual_chunk"] == 64
        assert cfg["fixed_position_ids"] is True
        assert cfg["execution_sha"] == digest(Path(__file__).with_name("fast256.py"))
    else:
        assert not PROFILE.intersection(cfg) and cfg["visual_chunk"] == 16
        if cfg.get("image_size") == 256:
            assert len(rows) < SWITCH
    for r in rows:
        on = "visual_switch" in cfg and r["step"] >= SWITCH
        assert r.get("visual_chunk", 16) == (64 if on else 16)
        assert r.get("fixed_position_ids", False) is on
        if on and r["step"] == SWITCH:
            assert r["changed_visual"] == 197 and r["target_grad"] > 0


def transition(folder, cfg, rows):
    path = folder / f"reference-{SWITCH:03}.json"
    if not path.exists() or len(rows) < SWITCH:
        return None
    old, new = read(path), rows[SWITCH-1]
    assert old["layout"] == cfg["layout"] and old["seed"] == cfg["seed"]
    assert old["step"] == new["step"] == SWITCH and new["length"] == 64
    assert old["ids"] == new["ids"] and old["anchor"] == new["anchor"]
    assert old["changed_visual"] == new["changed_visual"] == 197
    keys = ("loss", "pred", "ar64", "persistence", "grad", "visual_grad", "target_grad",
            "H_energy", "Z_energy", "wall_s", "peak_MiB")
    assert all(math.isfinite(r[k]) for r in (old, new) for k in keys)
    return {k: dict(before=old[k], after=new[k], delta=new[k]-old[k]) for k in keys}



def folders(root):
    return {"full256": root / "full/runs", "hybrid256": root / "hybrid/runs",
            "full512": root.parent / "smol_full/runs", "hybrid512": root.parent / "smol_d/runs"}


def load_world(folder, arm, seed, size):
    path = folder / str(seed) / "world.json"
    if not path.exists():
        return None, []
    data = read(path)
    cfg, rows = data["spec"], data["rows"]
    assert cfg["layout"] == ARMS[arm] and cfg["seed"] == seed and cfg.get("image_size", 512) == size
    assert cfg["mode"] == ("Full" if arm == "full" else "D")
    assert cfg["trainable_vision"] == 86433024 and cfg["batch"] == 128
    assert len(rows) == data["step"] <= STEPS
    for i, row in enumerate(rows, 1):
        assert row["step"] == i and len(row["ids"]) == 128 and row["active_visual"] == 197
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
        if row["batch"] == 1:
            assert row["changed_visual"] == 197 and row["target_grad"] > 0
        assert abs(row["sadl"] - .01 * row["sadl_raw"]) < 1e-5
    check_execution(cfg, rows)
    return cfg, rows


def match(left, right):
    (a, x), (b, y) = left, right
    if not x or not y:
        return 0
    exclude = {"mode", "layout", "attention", "entry_sha", "sequence_sha"}
    if a.get("image_size", 512) != b.get("image_size", 512):
        assert a["layout"] == b["layout"]
        exclude = {"image_size", "experiment_sha", "control_sha", "policy_sha"}
    # Each execution schedule is validated on load. Mixed old/new metadata
    # is possible while one arm is still on the last pre-switch checkpoint.
    if ("visual_switch" in a) != ("visual_switch" in b):
        exclude |= PROFILE | {"visual_chunk"}
    assert {k: v for k, v in a.items() if k not in exclude} == {k: v for k, v in b.items() if k not in exclude}
    for p, q in zip(x, y):
        if a.get("image_size") == b.get("image_size"):
            assert p.get("visual_chunk", 16) == q.get("visual_chunk", 16)
            assert p.get("fixed_position_ids", False) == q.get("fixed_position_ids", False)
        assert all(p[k] == q[k] for k in ("step", "epoch", "length", "batch", "anchor", "ids"))
    return min(len(x), len(y))


def completed(d, cfg, weights):
    if not (d / "complete.json").exists():
        return False
    final, world = read(d / "complete.json"), read(d / "world-done.json")
    assert world["config"] == cfg and world["steps"] == read(d / "world.json")["step"] == STEPS
    assert final["world"] == world["cal"] and final["seed"] == cfg["seed"]
    assert final["steps"] == 20000 and final["iters"] == 96 and final["visual_parameters"] == 86433024
    assert final["batch"] == 32 and final["execute"] == 5 and final["predict"] == 8
    for epoch in range(1, 11):
        for bn in ("raw", "cal"):
            v = read(d / f"val-{epoch:02}-{bn}.json")
            assert (v["epoch"], v["bn"], v["n"]) == (epoch, bn, 56832)
    for stage, n in (("sft", 20000), ("rl", 96)):
        record = read(d / f"{stage}.json")
        assert record["step"] == n and record["spec"]["seed"] == cfg["seed"]
        assert record["spec"]["world"] == world["cal"]
        assert all(final[k] == v for k, v in record["spec"].items())
        for cond in CONDITIONS:
            check_test(read(d / f"test-{stage}-{cond}.json"))
    if weights:
        for name, key in (("cal-10", "world"), ("sft-final", "parent"), ("rl-final", "final")):
            assert digest(d / (name + ".pt")) == final[key]
    return True


def contrast(a, b):
    """Paired success difference a minus b. Four independent training seeds are the units."""
    differences = {}
    for seed in SEEDS:
        if seed not in a or seed not in b:
            continue
        left, right = a[seed], b[seed]
        assert len(left) == len(right) == 100
        wins = sum(x and not y for x, y in zip(left, right))
        losses = sum(y and not x for x, y in zip(left, right))
        differences[seed] = dict(wins=wins, losses=losses, delta_pp=wins-losses)
    result = dict(pairs=differences)
    if len(differences) == 4:
        ds = [v["delta_pp"] for v in differences.values()]
        result.update(mean_pp=st.mean(ds), sd_pp=st.stdev(ds))
    return result


def control(paths):
    result = {}
    for stage in STAGES:
        for condition in CONDITIONS:
            table = {}
            for label, folder in paths.items():
                hits = table[label] = {}
                for seed in SEEDS:
                    d = folder / str(seed)
                    path = d / f"test-{stage}-{condition}.json"
                    if not path.exists():
                        continue
                    record = read(d / f"{stage}.json")
                    assert record["step"] == (20000 if stage == "sft" else 96)
                    assert record["spec"]["seed"] == seed
                    assert record["spec"]["world"] == read(d / "world-done.json")["cal"]
                    test = read(path)
                    check_test(test)
                    hits[seed] = [r["success"] for r in test["rows"]]
            row = {}
            for label, values in table.items():
                counts = {k: sum(v) for k, v in values.items()}
                row[label] = dict(success_pct=counts)
                if len(counts) == 4:
                    row[label].update(mean=st.mean(counts.values()), sd=st.stdev(counts.values()))
            for a, b in (("hybrid256","full256"), ("full256","full512"), ("hybrid256","hybrid512")):
                row[a+"-"+b] = contrast(table[a], table[b])
            result[stage+"_"+condition] = row
    return result


def timings(folder, cfg, rows):
    result = []
    for r in rows:
        f = folder / f"timing-{r['step']:03}.json"
        if not f.exists() or r["batch"] == 1 or r["step"] == SWITCH:
            continue
        t = read(f)
        assert t["layout"] == cfg["layout"] and t["seed"] == cfg["seed"] and t["image_size"] == 256
        assert all(t[k] == r[k] for k in ("step","batch","epoch","length","seconds","wall_s","peak_MiB"))
        assert "4090" in t["device"] and math.isclose(t["total_s"], t["seconds"] + t["commit_s"])
        result.append(dict(t, chunk=r.get("visual_chunk", 16)))
    return result


def speed(samples):
    if not samples:
        return {}
    mean = lambda k: st.mean(t[k] for t in samples)
    return dict(n=len(samples), seconds=mean("seconds"), commit_s=mean("commit_s"),
                total_s=mean("total_s"), peak_MiB=max(t["peak_MiB"] for t in samples),
                reserved_MiB=max(t["reserved_MiB"] for t in samples),
                frames_s=mean("frames") / mean("total_s"))


def audit(root, weights=False):
    assert __debug__
    paths = folders(root)
    runs, pairing, done = {}, {}, {}
    for seed in SEEDS:
        data = {k: load_world(folder, k[:-3], seed, int(k[-3:])) for k, folder in paths.items()}
        pairing[seed] = {"arms": match(data["full256"], data["hybrid256"])}
        for arm in ARMS:
            key = arm+"256"
            cfg, rows = runs[arm,seed] = data[key]
            pairing[seed][arm] = match(data[key], data[arm+"512"])
            done[arm,seed] = completed(paths[key] / str(seed), cfg, weights)
    return runs, pairing, all(done.values())


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    _, pairs, complete = audit(root, weights=True)
    print(json.dumps(pairs))
    print("complete" if complete else "pending")
