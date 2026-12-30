"""Four-rank evaluation using the existing PushT phase_policy and simulator runtime.

Run with torchrun, --fresh pointing to the experiment runtime and --output
pointing to a dedicated evaluation directory. This file has no training path.
"""
import argparse
from pathlib import Path
import sys
import time


from action_periods import (
    BLOCK, BOOTSTRAPS, BOOTSTRAP_SEED, HORIZON, PERIODS, PLAN, SEEDS, STAGES, STRIDE,
    PeriodActor, comparisons, replay_check, require, validate_rows,
)


def checkpoint_spec(runtime):
    """Check the same parent, expert, optimizer endpoints and six completed tests."""
    import torch

    root, read, sha = runtime.DEST, runtime.read, runtime.tower.sha
    sft = read(root / "sft.json")
    ppo = read(root / "ppo.json")
    require(sft["spec"] == runtime.source() and sft["steps"] == 1250, "wrong SFT source")
    require(ppo["spec"]["sft"] == sft["sha"] and ppo["iterations"] == 96,
            "wrong PPO parent or iteration")
    require(ppo["spec"]["trainer"] == sha(root.parent / "ppo_expert.py")
            and ppo["spec"]["rounds"] == 2, "PPO trainer mismatch")
    tests = {"clean", "clean_reset", "clean_masked", "dark", "shadow", "noise"}
    for stage, info, history, count, updates in [
        ("sft", sft, "learning.json", 25, 1250),
        ("ppo", ppo, "ppo-training.json", 96, 192),
    ]:
        meta = read(root / history)
        complete = read(root / stage / "complete.json")
        export = root / f"{stage}.pt"
        require(info["sha"] == complete["sha"] == sha(export), "wrong checkpoint digest")
        require(set(complete["scores"]) == tests, "missing upstream evaluation")
        for cond in tests:
            q = read(root / stage / f"{cond}.json")
            validate_rows(q["rows"])
            require(q["sha"] == info["sha"] and
                    q["summary"] == complete["scores"][cond] == runtime.summarize(q["rows"]),
                    f"inconsistent {stage} {cond} receipt")
        ck = torch.load(root / f"{stage}-last.pt", weights_only=True, map_location="cpu", mmap=True)
        require(ck["spec"] == meta["spec"] == info["spec"] and
                len(ck["records"]) == count and ck["records"] == meta["rows"],
                "partial training checkpoint")
        require(len(ck["rng"]) == 4 and all(len(x) == 2 for x in ck["rng"]),
                "missing per-rank RNG")
        states = ck["opt"]["state"]
        require({int(s["step"]) for s in states.values()} == {updates}, "wrong optimizer step")
        weights = torch.load(export, weights_only=True, map_location="cpu", mmap=True)
        prefix = "actor." if stage == "ppo" else ""
        require(len(weights) == 155 and all(torch.equal(v, ck["model"][prefix + k])
                                           for k, v in weights.items()), "stale export")
        require(all(torch.isfinite(x).all() for x in ck["model"].values())
                and all(torch.isfinite(t).all() for s in states.values()
                        for t in s.values() if torch.is_tensor(t)), "nonfinite training state")
        del ck, weights, states
    return {
        "sft": sft["sha"], "ppo": ppo["sha"], "world": sft["spec"]["cal"],
        "pretrain": sft["spec"]["arm"], "precision": sft["spec"]["precision"],
        "source": sha(Path(__file__)), "schedule": sha(Path(__file__).with_name("action_periods.py")),
        "policy": sha(runtime.__file__), "simulator_loop": sha(root.parent.parent / "evaluate.py"),
        "seeds": list(SEEDS), "block": BLOCK, "plan": PLAN, "periods": list(PERIODS),
        "horizon": HORIZON, "observe_every": STRIDE, "condition": "clean",
        "noise": "original stream at multiples of 50, otherwise seed 2000000 + 300 * batch_seed + t",
        "bootstrap_draws": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
    }


def run_part(runtime, pool, actor, rank, k):
    start = SEEDS[rank * BLOCK]
    wrapped = PeriodActor(actor, k)
    tic = time.monotonic()
    rows, _ = runtime.run_batch(pool, wrapped, start, "clean", n=BLOCK, horizon=HORIZON, film=False)
    elapsed = time.monotonic() - tic
    validate_rows(rows, range(start, start + BLOCK))
    require(wrapped.plans == max((r["steps"] + k - 1) // k for r in rows),
            "wrong number of policy calls")
    return dict(rows=rows, seconds=elapsed, calls=wrapped.plans,
                start_sha=wrapped.start_sha, first_plan_sha=wrapped.first_plan_sha)


def combine(runtime, out, spec, stage, k):
    parts = []
    for rank in range(4):
        q = runtime.read(out / f"{stage}-{k}-{rank}.json")
        require(q["spec"] == spec and (q["stage"], q["period"], q["rank"]) == (stage, k, rank),
                "stale evaluation shard")
        validate_rows(q["rows"], SEEDS[BLOCK * rank:BLOCK * (rank + 1)])
        parts.append(q)
    rows = [r for part in parts for r in part["rows"]]
    validate_rows(rows)
    summary = runtime.summarize(rows)
    summary["decisions"] = sum((r["steps"] + k - 1) // k for r in rows)
    summary["at_least_80"] = sum(r["coverage"] >= .8 for r in rows)
    summary["rollout_seconds"] = max(q["seconds"] for q in parts)
    return dict(spec=spec, stage=stage, period=k, rows=rows, summary=summary,
                starts=[q["start_sha"] for q in parts],
                first_plans=[q["first_plan_sha"] for q in parts])


def evaluate(runtime, out):
    import torch
    import torch.distributed as dist

    rank, cpu, net = runtime.init()
    save, read = runtime.tower.atomic, runtime.read
    permit = [None]
    if rank == 0:
        spec = checkpoint_spec(runtime)
        if (out / "spec.json").exists():
            require(read(out / "spec.json") == spec, "output belongs to a different experiment")
        require(not (out / "complete.json").exists(), "already completed")
        save(out / "spec.json", spec)
        permit[0] = spec
        print("Verified both final exports, parent checks and all prior evaluations", flush=True)
    dist.broadcast_object_list(permit, src=0, group=cpu)
    spec = permit[0]
    net.requires_grad_(False).eval()
    actor = runtime.Actor(net)
    require(actor.net.config.chunk_size == PLAN and not actor.mask_world, "wrong policy mode")
    pool = runtime.Pool(3)
    groups, scores, replay, first = {}, {}, {}, {}
    initial = None
    try:
        with torch.no_grad():
            for k in PERIODS:
                for stage in STAGES:
                    label = f"{stage}-{k}"
                    path = out / f"{label}-{rank}.json"
                    if not path.exists():
                        state = torch.load(runtime.DEST / f"{stage}.pt", weights_only=True,
                                           map_location="cpu", mmap=True)
                        net.load_state_dict(state, strict=True)
                        del state
                        if not rank:
                            print("Starting", label, flush=True)
                        part = run_part(runtime, pool, actor, rank, k)
                        save(path, dict(spec=spec, rank=rank, stage=stage, period=k, **part))
                    dist.barrier(group=cpu)
                    if not rank:
                        record = combine(runtime, out, spec, stage, k)
                        if initial is None:
                            initial = record["starts"]
                        require(record["starts"] == initial, "initial pixels or positions changed")
                        if k == PLAN:
                            first[stage] = record["first_plans"]
                            original = read(runtime.DEST / stage / "clean.json")["rows"]
                            replay[stage] = replay_check(record["rows"], original)
                            print("50-step replay", stage, replay[stage], flush=True)
                        require(first[stage] == record["first_plans"], "initial noise or plan changed")
                        groups[stage, k] = record["rows"]
                        scores[label] = record["summary"]
                        save(out / f"{label}.json", record)
                        save(out / "progress.json", dict(spec=spec, scores=scores, replay=replay))
                        print("Finished", label, scores[label], flush=True)
                    dist.barrier(group=cpu)
    finally:
        pool.close()
    dist.barrier(group=cpu)
    if not rank:
        save(out / "complete.json", dict(spec=spec, scores=scores, replay=replay,
                                         contrasts=comparisons(groups)))
        print("All eight paired groups committed", flush=True)
    dist.barrier(group=cpu)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root, out = args.fresh.resolve(), args.output.resolve()
    require(out.parent == root and out.name.startswith("periods"), "use a separate output directory")
    sys.path.insert(0, str(root))
    import phase_policy as runtime
    import evaluate as loop

    require(runtime.DEST == root / "decision" and runtime.run_batch is loop.run_batch,
            "unexpected policy runtime")
    require((loop.EVERY, loop.BLOCK, loop.CHUNK, loop.HORIZON) == (STRIDE, BLOCK, PLAN, HORIZON),
            "incompatible rollout settings")
    evaluate(runtime, out)


if __name__ == "__main__":
    main()
