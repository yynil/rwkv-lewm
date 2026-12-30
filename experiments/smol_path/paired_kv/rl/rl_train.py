"""Run a paired experiment using the fitted actor, study evaluator and simulator pool."""

import json
import time
import torch
import numpy as np

import rl_policy as rl
import rl_state
from collect import collect


def config(seed, method, parent, code):
    assert method in ("PPO", "FPO", *rl.SUCCESS_METHODS)
    result = dict(
        seed=seed,
        method=method,
        parent_sha=parent,
        parent_step=40000,
        model="Hybrid",
        code=code,
        lr=rl.LR,
        group=rl.GROUP,
        batch=rl.BATCH,
        trainable=99880992,
        critic_lr=rl.CRITIC_LR if method != "FPO" else None,
        clip=rl.CLIP,
        frozen_vision=True,
        frozen_world=True,
        frozen_connector=True,
        passes=rl.PASSES,
        iterations=rl.ITERS,
        sigma=rl.SIGMA,
        horizon=rl.HORIZON,
        interval=rl.EXEC,
        plan=rl.CHUNK,
        flow=10,
        eval_batch=10,
        eval_steps=list(rl.EVALUATIONS),
        starts=[1000, 1099],
        eval_seed=1000,
        new_starts=[73000, 73099],
        new_seed=73000,
    )

    if method in rl.SUCCESS_METHODS:
        result.update(
            reward="terminal_success_only",
            gamma=1.0,
            gae_lambda=rl.GAE_LAMBDA,
            score="flow_matching",
            flow_draws=rl.DRAWS,
            advantage="GAE",
            critic_remaining_time=True,
            alternate_jitter=(method == "Drep"),
        )
    return result


def match_reference(reference, spec, proof, raw, read):
    """Compare commands and terminal events. Only the reward definition is different."""
    assert reference is not None and spec["method"] == "D"
    for name in ("FPO", "PPO"):
        path = reference / f"{name}-{spec['seed']}"
        baseline = read(path / "first.json")
        for k in ("parent", "stream", "sample", "normalized", "decisions", "commands", "train"):
            assert proof[k] == baseline[k], f"round 1 differs in {name} {k}"
        np.testing.assert_allclose(raw, read(path / "precision.json"), rtol=0, atol=1e-12)
    assert proof["mean_return"] == proof["train"]["rate"]


def first_pair(folder, spec, meta, q, stop, reference=None):
    """Check the shared behavior data before updates and isolate the jitter replicate."""
    # Simulator polygon intersections may differ below training precision.
    # Compare the same initial policies separately from any changes to their rewards.
    raw = meta.pop("raw_peaks")
    q.tower.atomic(folder / "precision.json", raw)
    proof = dict(parent=spec["parent_sha"], code=spec["code"], **meta)
    proof["train"] = dict(meta["train"], coverage=float(np.float32(meta["train"]["coverage"])))
    path = folder / "first.json"
    if path.exists():
        assert q.read(path) == proof
    else:
        q.tower.atomic(path, proof)
    is_d = spec["method"] in rl.SUCCESS_METHODS
    if is_d:
        assert meta["mean_return"] == meta["train"]["rate"]
        if spec["method"] == "D":
            match_reference(reference, spec, proof, raw, q.read)
        other = "Drep" if spec["method"] == "D" else "D"
    else:
        other = "FPO" if spec["method"] == "PPO" else "PPO"
    peer = folder.parent / f"{other}-{spec['seed']}" / "first.json"
    start = time.monotonic()
    while not peer.exists():
        stop()
        assert time.monotonic() - start < 1200
        time.sleep(1)
    if is_d:
        other_proof = q.read(peer)
        for k in ("parent", "common_draws", "code"):
            assert proof[k] == other_proof[k]
        for k in ("jitter", "stream", "commands"):
            assert proof[k] != other_proof[k]
        print(folder.name, "verified D initial rollouts and draw pairing", flush=True)
        return
    assert q.read(peer) == proof, "Different initial trajectories"
    theirs = q.read(peer.parent / "precision.json")
    np.testing.assert_allclose(raw, theirs, rtol=0.0, atol=1e-12)
    print(
        folder.name,
        "max paired difference in float64 peak coverage",
        float(np.abs(np.subtract(raw, theirs)).max()),
        flush=True,
    )


def run(q, tr, actor, prior, folder, spec, stop, study, digest, validate, *, reference=None):
    folder.mkdir(exist_ok=True)
    atomic = q.tower.atomic
    file = folder / "spec.json"
    if file.exists():
        assert q.read(file) == spec
    else:
        atomic(file, spec)
    seed, method = spec["seed"], spec["method"]
    if method in rl.SUCCESS_METHODS:
        assert reference is not None
        assert q.read(reference / "complete.json")["episodes"] == 2000
        ref_rows = q.read(reference / f"FPO-{seed}" / "curve.json")
        assert len(ref_rows) == rl.ITERS
    study.seed_current(seed + 40_000)
    learner = rl.Learner(actor, method, seed)
    last = folder / "last.pt"
    saved = 0

    def status(phase, j, n=0):
        atomic(
            folder / "status.json",
            dict(
                phase=phase,
                step=j,
                saved=saved,
                episodes=n,
                time=time.time(),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            ),
        )

    def evaluate(j, sha, held=False):
        tag = "new" if held else "eval"

        def cb(_, step, n):
            status(tag, step, n)

        study.evaluate(q, actor, actor.net, folder, spec, j, sha, stop, cb, validate, held=held)
        actor.net.eval()
        live = q.read(folder / f"{tag}-{j:05}.json")
        source = q.read(prior / f"{tag}-40000.json")
        for a, b in zip(live["blocks"], source["blocks"], strict=True):
            assert all(a[k] == b[k] for k in ("start_sha", "first_noise_sha"))
        return live["summary"]

    rows = []
    sha = spec["parent_sha"]
    if last.exists():
        status("resume", 0)
        rows, sha = rl_state.restore(last, spec, learner, tr)
        saved = len(rows)
        if saved == 1:
            atomic(folder / "restart.json", dict(step=saved, sha=sha, restored=True))
        print(folder.name, "resumed", saved, sha[:12], flush=True)
    atomic(folder / "curve.json", rows)
    scores = {}
    pool = None
    try:
        for j in range(1, rl.ITERS + 1):
            stop()
            if j > len(rows):
                status("collect", j)
                if pool is None:
                    pool = q.Pool(3)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                batch, meta = collect(
                    pool, actor, seed, j, stop, digest, validate, q.summarize, method=method
                )
                sampled = time.monotonic()
                if method == "D":
                    assert meta["stream"] == ref_rows[j - 1]["stream"]
                if j == 1:
                    status("match", j)
                    first_pair(folder, spec, meta, q, stop, reference)
                status("update", j)
                update_start = time.monotonic()
                stats = learner.train(batch, j, stop)
                torch.cuda.synchronize()
                del batch
                row = dict(
                    step=j,
                    **meta,
                    **stats,
                    collect_s=sampled - start,
                    update_s=time.monotonic() - update_start,
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                )
                json.dumps(row, allow_nan=False)
                rows.append(row)
                atomic(folder / "curve.json", rows)
                print(folder.name, "update", j, json.dumps(row, separators=(",", ":")), flush=True)
                if j in rl.SAVE:
                    status("checkpoint", j)
                    sha = rl_state.save(last, spec, rows, learner, tr, atomic, stop)
                    saved = j
                    if j == 1:
                        assert sha != spec["parent_sha"]
                        # Build an independent optimizer and actually continue from reloaded state.
                        del learner
                        torch.cuda.empty_cache()
                        learner = rl.Learner(actor, method, seed)
                        recovered, key = rl_state.restore(last, spec, learner, tr)
                        assert sha == key and rows == recovered
                        atomic(folder / "restart.json", dict(step=j, sha=sha, restored=True))
                    print(folder.name, "checkpoint", j, sha[:12], flush=True)
            if j in rl.EVALUATIONS:
                if j == saved:
                    study.sync_link(last, folder / f"step-{j:05}.pt")
                    scores[str(j)] = evaluate(j, sha)
                else:
                    assert j < saved
                    old = q.read(folder / f"eval-{j:05}.json")
                    assert old["spec"] == spec and old["step"] == j
                    validate(old["rows"], range(1000, 1100))
                    assert old["summary"] == q.summarize(old["rows"])
                    scores[str(j)] = old["summary"]
    finally:
        if pool is not None:
            pool.close()
    assert saved == rl.ITERS == len(rows) and sha == tr.digest(tr.saved_state(actor.net))
    new = evaluate(saved, sha, True)
    receipt = dict(
        step=saved,
        spec=spec,
        sha=sha,
        scores=scores,
        new=new,
        env_steps=sum(r["train"]["steps"] for r in rows),
        episodes=len(rows) * rl.BATCH,
    )
    atomic(folder / "complete.json", receipt)
    status("complete", saved, 100)
    print(folder.name, "complete", receipt, flush=True)
