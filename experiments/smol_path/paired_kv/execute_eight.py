"""Run a clean PushT block using a fitted SimulatorActor and the existing worker pool.

The paired stream keeps the previous 25-start noise schedule. For the study
stream seed torch once with 1000 before the ten consecutive ten-start blocks.
The caller supplies a frozen model in eval mode and normalization statistics.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from action_periods import digest, validate_rows


@torch.no_grad()
def run(pool, actor, begin, *, stream="paired", reset=False, first=1000):
    k = 8
    n = 25 if stream == "paired" else 10
    if stream not in ("paired", "study") or begin not in range(first, first + 100, n):
        raise ValueError("Invalid evaluation block")
    if first != 1000 and (stream != "study" or first < 1100):
        raise ValueError("Reserved starts must be disjoint from the study")
    device = actor.pm.device
    seeds = np.arange(begin, begin + n)
    cur, _ = pool.call("reset", seeds)
    initial = digest(cur[0], cur[1])
    seed = 87005 + begin - 1000
    actor.reset(n, False, seed)
    alive = np.ones(n, bool)
    steps, oo = np.zeros((2, n), np.int64)
    peak = np.zeros(n)
    good = np.zeros(n, bool)
    # The training cache includes every observation phase 0..4. Every
    # phase uses only its own previous observation and five executed actions.
    past = [None] * 5
    states = [None] * 5
    d = []
    fixed = (
        {i: torch.randn((n, 50, 32), device=device, generator=actor.gen) for i in range(0, 300, 50)}
        if stream == "paired"
        else {}
    )
    t = 0
    while t < 300:
        phase = t % 5
        v = actor.front(torch.from_numpy(cur[0]))
        if actor.net.hybrid:
            z = actor.world.encode(v)[1]
            if t >= 5:
                assert len(d) == 5
                u = torch.as_tensor(np.stack(d, 1), device=device, dtype=torch.float32)
                _, states[phase] = actor.world.step(past[phase], states[phase], u)
            past[phase] = z
        if t % k == 0:
            p = (torch.as_tensor(cur[1], dtype=torch.float32, device=device) - actor.pm) / actor.ps
            w = actor.query(z, None if reset else states[phase]) if actor.net.hybrid else None
            if stream == "paired":
                noise = (
                    fixed[t]
                    if t % 50 == 0
                    else torch.randn(
                        (n, 50, 32),
                        device=device,
                        generator=torch.Generator(device=device).manual_seed(
                            2000000 + 300 * seed + t
                        ),
                    )
                )
            else:
                noise = torch.normal(mean=0.0, std=1.0, size=(n, 50, 32), device=device)
            if t == 0:
                draw = digest(noise.cpu().numpy())
            plan = (actor.net.plan(v, w, p, noise) * actor.ad + actor.am).cpu().numpy()
            assert np.isfinite(plan).all() and plan.shape == (n, 50, 2)
            if t == 0:
                first = digest(plan)
        m = 1 if actor.net.hybrid else min(k, 300 - t)
        act = plan[:, t % k : t % k + m]
        cur, _ = pool.call("step", act)
        taken, hit, best, _, done = cur[6].T
        assert np.array_equal(taken > 0, alive) and ((taken == m) | (done == 1)).all()
        steps += taken.astype(int)
        oo += (((act < 0) | (act > 512)).any(-1) & (np.arange(m)[None, :] < taken[:, None])).sum(1)
        peak = np.maximum(best, peak)
        good |= hit.astype(bool)
        alive = ~done.astype(bool)
        if not alive.any():
            break
        if actor.net.hybrid:
            d = (d + [np.where(alive[:, None], cur[5][:, 0], 0.0)])[-5:]
        t += m
    assert not alive.any()
    rows = [
        dict(seed=int(s), steps=int(j), coverage=float(c), success=bool(ok), outside=int(o))
        for s, j, c, ok, o in zip(seeds, steps, peak, good, oo, strict=True)
    ]
    validate_rows(rows, seeds)
    return dict(
        rows=rows, start_sha=initial, first_plan_sha=first, first_noise_sha=draw, calls=t // k + 1
    )
