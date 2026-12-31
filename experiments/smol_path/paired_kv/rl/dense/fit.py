"""Dense reward branch of the D training loop, using the same evaluator and checkpoint helpers."""

import json
import time
from dataclasses import asdict

import rl_policy as rl
import rl_state
import torch
from explore import record_batch
from reward import WEIGHTS
from rl_train import config, first_pair
from update import apply_record


def spec_for(previous, code, scale):
    original = config(
        previous["seed"], previous["method"], previous["parent_sha"], previous["code"]
    )
    if original != previous:
        raise ValueError("D reference changed")
    return dict(
        previous,
        code=code,
        reward="sft_potential_v2",
        scale=asdict(scale),
        weights=list(WEIGHTS),
        reference_code=previous["code"],
    )


def run(
    q, tr, actor, prior, folder, spec, stop, study, digest, validate, *, reference, terminal, scale
):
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
    reference_rows = q.read(terminal / folder.name / "curve.json")
    assert len(reference_rows) == rl.ITERS
    study.seed_current(seed + 40_000)
    learner = rl.Learner(actor, method, seed)
    last = folder / "last.pt"
    saved = 0

    def status(phase, j, n=0):
        atomic(
            folder / "status.json",
            {
                "phase": phase,
                "step": j,
                "saved": saved,
                "episodes": n,
                "time": time.time(),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            },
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
            atomic(folder / "restart.json", {"step": saved, "sha": sha, "restored": True})
        print(folder.name, "resumed", saved, sha[:12], flush=True)
    if saved:
        for row in rows:
            p = folder.parent / "training" / folder.name / f"round-{row['step']:05d}.npz"
            assert q.tower.sha(p) == row["trajectory_sha"]
            assert q.tower.sha(p.with_suffix(".credit.npz")) == row["credit_sha"]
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
                policy = tr.digest(tr.saved_state(actor.net))
                batch, meta, trace, archive = record_batch(
                    pool,
                    actor,
                    seed,
                    j,
                    method,
                    folder.parent / "training",
                    policy,
                    stop,
                    digest,
                    validate,
                    q.summarize,
                )
                ref = reference_rows[j - 1]
                keys = ["stream", "common_draws", "jitter"]
                if j == 1:
                    keys += ["commands", "normalized", "decisions", "sample", "rewards"]
                    assert policy == spec["parent_sha"]
                if any(meta[key] != ref[key] for key in keys):
                    raise ValueError("D reference draw or first trajectory mismatch")
                sampled = time.monotonic()
                if method == "D":
                    assert meta["stream"] == ref_rows[j - 1]["stream"]
                if j == 1:
                    status("match", j)
                    first_pair(folder, spec, meta, q, stop, reference)
                status("update", j)
                update_start = time.monotonic()
                stats = apply_record(learner, j, scale, stop, batch, {}, trace, archive)
                torch.cuda.synchronize()
                del batch, trace
                row = dict(
                    step=j,
                    **meta,
                    **stats,
                    collect_s=sampled - start,
                    update_s=time.monotonic() - update_start,
                    peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                )
                # A numpy scalar can pass a JSON check yet fail safe checkpoint loading.
                row = json.loads(json.dumps(row, allow_nan=False))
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
                        atomic(folder / "restart.json", {"step": j, "sha": sha, "restored": True})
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
    receipt = {
        "step": saved,
        "spec": spec,
        "sha": sha,
        "scores": scores,
        "new": new,
        "env_steps": sum(r["train"]["steps"] for r in rows),
        "episodes": len(rows) * rl.BATCH,
    }
    atomic(folder / "complete.json", receipt)
    status("complete", saved, 100)
    print(folder.name, "complete", receipt, flush=True)
