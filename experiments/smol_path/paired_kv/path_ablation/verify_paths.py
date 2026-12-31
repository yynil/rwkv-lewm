"""Check packed PushT data and score only complete, matched five-way blocks."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from action_periods import digest
from cadence import decode
from run_paths import checksum, read
from timing import summary

ARMS = ("full", "reset", "no_world", "no_direct", "neither")
SEEDS = (1000, 2000)
PANELS = {73000: "new", 1000: "eval"}


def source_sha(reset):
    paths = ["run_paths.py", "path_masks.py", "accelerate_eval.py"]
    if reset:
        paths.append("history.py")
    return hashlib.sha256(b"".join(Path(__file__).with_name(k).read_bytes() for k in paths)).hexdigest()


def prefix(root, first, seed, block, arm):
    folder = "history" if arm == "reset" else "results"
    return root / folder / f"{first}-{seed}-{block}-{arm}"


def verify_file(path, ref, first, seed, block, arm):
    record = read(path.with_suffix(".json"))
    data = path.with_suffix(".npz")
    assert record["archive"] == checksum(data), path.name
    assert record["arm"] == arm and record["code"] == source_sha(arm == "reset")
    assert (record["first"], record["seed"], record["block"]) == (first, seed, block)
    assert ref["step"] == 40_000 and record["weight"] == ref["sha"]
    assert record["train_rms"] > 0 and np.isfinite(record["train_rms"])
    assert record["elapsed"] > 0 and np.isfinite(record["elapsed"])
    study = ref["blocks"][block]
    for key in ("start_sha", "first_noise_sha"):
        assert record[key] == study[key]
    assert (record["first_plan_sha"] == study["first_plan_sha"]) == record["same_first_plan_as_study"]
    with np.load(data, allow_pickle=False) as z:
        for key in ("weight", "arm", "seed", "first", "block", "base_stream", "code"):
            assert z[key].item() == record[key]
        a = {k: z[k] for k in ("seeds", "lengths", "hit", "action", "state", "coverage")}
        plan, when, agent, rgb = z["first_plan"], z["replans"], z["agent"], z["rgb"]
    np.testing.assert_array_equal(a["seeds"], np.arange(10) + first + 10 * block)
    lengths = a["lengths"]
    assert lengths.shape == a["hit"].shape == (10,) and a["hit"].dtype == np.bool_
    assert (lengths >= 1).all() and (lengths <= 300).all()
    n = int(lengths.sum())
    assert a["action"].shape == (n, 2) and a["coverage"].shape == (n,)
    assert a["state"].shape == (n+10, 14) and agent.shape == (n+10, 2)
    assert rgb.shape == (n+10, 96, 96, 3) and rgb.dtype == np.uint8
    assert plan.shape == (10, 50, 2) and digest(plan) == record["first_plan_sha"]
    assert all(np.isfinite(x).all() for x in (*a.values(), plan, agent))
    assert when.dtype == np.bool_
    clock = np.arange(300)[None, :]
    np.testing.assert_array_equal(when, (clock % 8 == 0) & (clock < lengths[:, None]))
    np.testing.assert_allclose(a["state"][:, 3:5], agent, atol=1e-9, rtol=0)
    start = np.cumsum(np.r_[0, lengths[:-1]+1])
    np.testing.assert_allclose(np.delete(a["state"][:, 8], start), a["coverage"], atol=1e-9, rtol=0)
    assert digest(rgb[start], agent[start]) == record["start_sha"]
    rows = decode(a, when)
    assert rows == record["rows"] and summary(rows) == record["stats"]
    head, curves, states, frames, motion = [], [], [], [], []
    for i, (offset, count) in enumerate(zip(start, lengths, strict=True)):
        pos = offset-i
        actions = a["action"][pos:pos+count]
        c = a["coverage"][pos:pos+count]
        assert ((c > .95).any() == a["hit"][i]) and not (c[:-1] > .95).any()
        assert count == 300 or a["hit"][i]
        np.testing.assert_array_equal(actions[:8], plan[i, :min(count, 8)])
        head.append(actions[:16].copy())
        curves.append(np.pad(np.maximum.accumulate(c), (0, 300-count), mode="edge"))
        states.append(a["state"][offset:offset+min(8,count)+1].copy())
        frames.append(digest(rgb[offset:offset+min(8,count)+1]))
        physical = a["state"][offset:offset+count+1]
        moved = np.linalg.norm(physical[:, :2] - physical[0, :2], axis=-1).max() > 1.
        motion.append((moved, c.max() - physical[0, 8]))
    return dict(record=record, head=head, states=states, frames=frames, plan=plan,
                curves=np.array(curves), motion=np.array(motion))


def verify_block(root, refs, first, block):
    items, pair_keys, starts, scales = {}, set(), set(), set()
    for seed in SEEDS:
        for arm in ARMS:
            path = prefix(root, first, seed, block, arm)
            sample = verify_file(path, refs[seed], first, seed, block, arm)
            r = sample["record"]
            pair_keys.add((r["start_sha"], r["first_noise_sha"], r["base_stream"]))
            scales.add(r["train_rms"])
            starts.add(tuple(x["seed"] for x in r["rows"]))
            items[seed, arm] = sample
        a, b = items[seed, "full"], items[seed, "reset"]
        np.testing.assert_array_equal(a["plan"], b["plan"])
        assert a["frames"] == b["frames"]
        for x, y in zip(a["head"], b["head"], strict=True):
            np.testing.assert_array_equal(x[:8], y[:8])
        for x, y in zip(a["states"], b["states"], strict=True):
            np.testing.assert_array_equal(np.delete(x, 8, 1), np.delete(y, 8, 1))
            np.testing.assert_allclose(x[:,8], y[:,8], rtol=0, atol=1e-12)
    assert len(pair_keys) == len(starts) == len(scales) == 1
    return items


def verified(root, fresh, final=True):
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    panels = {}
    scales = set()
    for first, subset in PANELS.items():
        refs = {s: read(fresh/f"study2/Hybrid-{s}/{subset}-40000.json") for s in SEEDS}
        assert len({ref["sha"] for ref in refs.values()}) == len(SEEDS)
        valid = []
        for block in range(10):
            files = [prefix(root, first, seed, block, arm).with_suffix(".json")
                     for seed in SEEDS for arm in ARMS]
            if not all(p.is_file() for p in files):
                if final:
                    raise ValueError(f"Incomplete panel {first} at block {block}")
                break
            items = verify_block(root, refs, first, block)
            scales.update(x["record"]["train_rms"] for x in items.values())
            valid.append(items)
        if valid:
            panels[first] = valid
    assert len(scales) <= 1
    if final:
        for folder, count in (("history",40), ("results",160)):
            for suffix in (".json",".npz"):
                assert len(list((root / folder).glob("*" + suffix))) == count
    return panels


def stack(blocks, arm, key):
    return np.array([[r[key] for batch in blocks for r in batch[seed,arm]["record"]["rows"]]
                     for seed in SEEDS])


def report(panels):
    for first, blocks in panels.items():
        full = stack(blocks, "full", "success")
        print("Panel", first, full.shape[1], "paired starts per fit")
        for arm in ARMS:
            good = stack(blocks, arm, "success")
            peak = stack(blocks, arm, "coverage")
            print(arm, good.sum(1).tolist(), "/", full.size, "peak", round(100*peak.mean(), 2),
                  "90+", stack(blocks, arm, "reach90").sum(), "lost", (full & ~good).sum(),
                  "gained", (good & ~full).sum(), "n actions", stack(blocks, arm, "steps").sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="Only score complete paired blocks so far")
    args = parser.parse_args()
    report(verified(Path(os.environ["W"]), Path(os.environ["F"]), final=not args.partial))
