"""Record complete exploratory rollouts BEFORE updating. Reuse the original D collector."""

import time
from pathlib import Path

import numpy as np
import rl_policy as rl
import torch
from collect import collect
from traces import TracePool, save_once


def record_batch(
    pool,
    actor,
    seed,
    j,
    method,
    folder,
    policy_sha,
    stop,
    digest,
    validate,
    summarize,
    *,
    reference=None,
):
    """Return the original batch and its immutable replay evidence. No optimizer is run."""
    if method not in rl.SUCCESS_METHODS or not policy_sha:
        raise ValueError("Expected a D or Drep sampling stream and a policy fingerprint")
    tap = TracePool(pool)
    path = Path(folder) / f"{method}-{seed}" / f"round-{j:05d}.npz"
    try:
        batch, meta = collect(tap, actor, seed, j, stop, digest, validate, summarize, method=method)
        trace = tap.finish(pixels=True)
        _archive(path, actor, batch, meta, trace, policy_sha, seed, j, method, digest, reference)
    except Exception:
        # Keep even a rejected/partial sensor stream for forensics. Never update from it.
        if tap.seeds is not None and tap.frames:
            quarantine = path.parent / "rejected"
            save_once(
                quarantine / f"{path.stem}-{time.time_ns()}.npz",
                seeds=tap.seeds,
                rgb=tap.frames,
                agent=tap.agents,
                action=tap.actions,
                simulator=tap.info,
                policy_sha=policy_sha,
                method=method,
                seed=seed,
                round=j,
            )
        raise
    stop()
    return batch, meta, trace, path


def _archive(path, actor, batch, meta, trace, policy_sha, seed, j, method, digest, reference):
    count = batch["count"].cpu().numpy()
    binary = batch["reward"].cpu().numpy()
    eps, eta = rl.draws(seed, j, actor.pm.device, repeat=method == "Drep")
    torch.testing.assert_close(batch["eps"], eps[: len(count)], rtol=0, atol=0)
    torch.testing.assert_close(
        batch["act"], batch["mu"] + rl.SIGMA * eta[: len(count)], rtol=0, atol=0
    )
    np.testing.assert_array_equal(trace["lengths"], count.sum(0))
    np.testing.assert_array_equal(trace["hit"], binary.sum(0))
    np.testing.assert_array_equal(trace["seeds"], rl.starts(seed, j))
    active = np.arange(rl.EXEC)[None, None, :] < count[:, :, None]
    actions = (batch["act"] * actor.ad + actor.am).cpu().numpy()
    np.testing.assert_array_equal(actions.swapaxes(0, 1)[active.swapaxes(0, 1)], trace["action"])
    if digest(actions[active]) != meta["commands"]:
        raise ValueError("Executed actions mismatch")
    # Reconstructed data must independently match the old behavior, noise and outcome hashes.
    hashes = ("stream", "commands", "sample", "normalized", "decisions", "common_draws", "jitter")
    if reference is not None and (
        reference["step"] != j or any(meta[k] != reference[k] for k in (*hashes, "rewards"))
    ):
        raise ValueError("Historical rollout did not reproduce. Do not label it as recovered")
    save_once(
        path,
        **trace,
        **{k: meta[k] for k in hashes},
        recovered=reference is not None,
        policy_sha=policy_sha,
        method=method,
        seed=seed,
        round=j,
        count=count,
        binary=binary,
        interval=rl.EXEC,
        horizon=rl.HORIZON,
        plan=rl.CHUNK,
        sigma=rl.SIGMA,
        mu=batch["mu"].cpu().numpy(),
        sampled=batch["act"].cpu().numpy(),
        eps=batch["eps"].cpu().numpy(),
        eta=eta[: len(count)].cpu().numpy(),
        action_scale=actor.ad.cpu().numpy(),
        action_offset=actor.am.cpu().numpy(),
    )
