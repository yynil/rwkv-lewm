"""On-policy data collection with the same five causal phases as execute_eight."""

import numpy as np
import torch
from rl_policy import (
    BATCH,
    GROUP,
    EXEC,
    HORIZON,
    SIGMA,
    starts,
    draws,
    rewards,
    success_rewards,
    SUCCESS_METHODS,
)


@torch.no_grad()
def collect(pool, actor, seed, j, stop, digest, validate, summarize, *, probe=False, method=None):
    n = BATCH
    limit = 16 if probe else HORIZON
    device = actor.pm.device
    actor.net.eval()
    seeds = np.array(starts(seed, j)) + (5_000_000 if probe else 0)
    obs, _ = pool.call("reset", seeds)
    for x in obs[:2]:
        assert np.array_equal(x, np.repeat(x[::GROUP], GROUP, axis=0))
    actor.reset(n, False, int(seeds[0]))
    eps, eta = draws(seed, j, device, repeat=method == "Drep")
    if method in SUCCESS_METHODS:
        initial_rgb, initial_xy = obs[0].copy(), obs[1].copy()
    stream = digest(seeds, obs[0], obs[1], eps.cpu().numpy(), eta.cpu().numpy())
    alive = np.ones(n, bool)
    steps, oo = np.zeros((2, n), np.int64)
    good = np.zeros(n, bool)
    peak = np.zeros(n)
    states, past = [None] * 5, [None] * 5
    d = []
    records = []
    commands = []
    counts, peaks, hits = [], [], []
    for t in range(limit):
        phase = t % 5
        if t % EXEC == 0:
            stop()
        v = actor.front(torch.from_numpy(obs[0]))
        z = actor.world.encode(v)[1]
        if t >= 5:
            assert len(d) == 5
            u = torch.as_tensor(np.stack(d, 1), device=device, dtype=torch.float32)
            _, states[phase] = actor.world.step(past[phase], states[phase], u)
        past[phase] = z
        if t % EXEC == 0:
            p = (torch.as_tensor(obs[1], device=device, dtype=torch.float32) - actor.pm) / actor.ps
            w = actor.query(z, states[phase])
            mu = actor.net.plan(v, w, p, eps[t // EXEC])[:, :EXEC].contiguous()
            a = mu + SIGMA * eta[t // EXEC]
            plan = (a * actor.ad + actor.am).cpu().numpy()
            assert plan.shape == (n, EXEC, 2) and np.isfinite(plan).all()
            commands.append(plan)
            records.append((v, w, p, mu, a))
            counts.append(np.zeros(n, np.int64))
            hits.append(np.zeros(n, np.float32))
            peaks.append(peak.copy())
        act = plan[:, t % EXEC : t % EXEC + 1]
        obs, _ = pool.call("step", act)
        taken, hit, best, _, done = obs[6].T
        assert np.array_equal(taken, alive) and not (good & hit.astype(bool)).any()
        counts[-1] += taken.astype(int)
        hits[-1] += hit
        steps += taken.astype(int)
        oo += ((act[:, 0] < 0) | (act[:, 0] > 512)).any(-1) & alive
        peak = np.maximum(peak, best)
        peaks[-1] = peak
        good |= hit.astype(bool)
        alive = ~done.astype(bool)
        if not alive.any():
            break
        d = (d + [np.where(alive[:, None], obs[5][:, 0], 0.0)])[-5:]
    rows = [
        dict(seed=int(s), steps=int(k), coverage=float(c), success=bool(ok), outside=int(o))
        for s, k, c, ok, o in zip(seeds, steps, peak, good, oo, strict=True)
    ]
    if not probe:
        assert not alive.any()
        validate(rows, seeds)
    batch = {
        key: torch.stack(xs)
        for key, xs in zip(("v", "w", "p", "mu", "act"), zip(*records, strict=True), strict=True)
    }
    batch["eps"] = eps[: len(records)]
    count = batch["count"] = torch.as_tensor(np.stack(counts), device=device)
    assert int(count.sum()) == int(steps.sum()) and count.max() <= EXEC
    best = torch.as_tensor(np.stack(peaks), device=device, dtype=torch.float32)
    hit = torch.as_tensor(np.stack(hits), device=device)
    if method in SUCCESS_METHODS:
        r = success_rewards(hit, count)
        np.testing.assert_array_equal(r.sum(0).cpu().numpy(), good.astype(np.float32))
        if not probe:
            assert np.array_equal(good, peak > 0.95)
            assert (steps[~good] == HORIZON).all()
    else:
        r = rewards(best, torch.cat((torch.zeros_like(best[:1]), best[:-1])), hit, count)
        np.testing.assert_allclose(
            r.sum(0).cpu().numpy(), good + 0.25 * peak - 0.05 * steps / HORIZON, atol=1e-6
        )
    batch["reward"] = r
    assert not r[count == 0].any()
    # Compare exactly what was sent to the environment while each episode was live.
    lengths = np.stack(counts)
    keep = np.arange(EXEC)[None, None, :] < lengths[:, :, None]
    executed = np.stack(commands)[keep]
    outcomes = good.astype(np.int64)
    if j == 1:
        raw = batch["act"].cpu().numpy()
        print(
            "first collection fingerprints",
            seed,
            dict(
                raw=digest(raw),
                normalized=digest(raw[keep]),
                actions=digest(executed),
                counts=digest(lengths),
                coverage=digest(peak),
                success=digest(outcomes),
                old=digest(raw, lengths, peak, good),
            ),
            flush=True,
        )
    meta = dict(
        stream=stream,
        sample=digest(executed, lengths, best.cpu().numpy(), outcomes),
        normalized=digest(batch["act"].cpu().numpy()[keep]),
        decisions=digest(lengths),
        rewards=digest(r.cpu().numpy()),
        commands=digest(executed),
        train=summarize(rows),
        mean_return=float(r.sum(0).mean()),
    )
    if method in SUCCESS_METHODS:
        meta["common_draws"] = digest(seeds, initial_rgb, initial_xy, eps.cpu().numpy())
        meta["jitter"] = digest(eta.cpu().numpy())
    if j == 1:
        meta["raw_peaks"] = peak.tolist()
    return batch, meta
