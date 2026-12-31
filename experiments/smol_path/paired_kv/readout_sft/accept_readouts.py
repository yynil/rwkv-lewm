"""Local GPU acceptance on real batches. Never writes to the experiment output tree."""

import argparse
from pathlib import Path

from run_readouts import build
from protocol import ARMS, read


def controls(q, actor, data, router, arm):
    import torch
    import numpy as np
    from cadence import base_draws

    # Check all five observation phases against independent causal episode replay.
    ep, frame, ends, pos, act = q.demo_arrays()
    start = np.flatnonzero(frame == 0)
    start = start[ends - start >= 20][:10]
    pos, act = pos.cuda(), act.cuda()
    worst = 0.0
    net = actor.net.eval()
    with torch.no_grad():
        for phase in range(5):
            state = None
            for t in (phase, phase + 5, phase + 10):
                ix = start + t
                grid = data.dataset.grid[ix]
                z = actor.world.encode(grid)[1]
                w = actor.query(z, state)
                frozen = data.load(ix)[1]
                error = float((w - frozen).norm() / frozen.norm().clamp_min(1e-8))
                worst = max(worst, error)
                assert error < 0.025, (arm, phase, t, error)
                if arm == "C":
                    assert torch.equal(w[:, 1], z)
                    assert float((z - frozen[:, 1]).norm() / z.norm()) < 0.025
                ids = ix[:, None] + np.arange(5)
                assert np.all(ep[ids] == ep[ix, None])
                _, state = actor.world.step(z, state, act[ids] - pos[ids])
        p = data.load(ix)[2]
        eps = next(base_draws(1000, actor.pm.device))[0]

        def plan(v, features):
            a = net.plan(v, features, p, eps)
            assert a.shape == (10, 50, 2) and torch.isfinite(a).all()
            return a

        a = plan(grid, w)
        assert torch.equal(a, plan(grid.roll(1, 0) * 2, w)) == (arm != "A")
        assert not torch.equal(a, plan(grid, w.roll(1, 0)))
        if arm in ("B", "C"):
            changed = w.clone()
            changed[:, 2:] = torch.randn_like(changed[:, 2:])
            if arm == "B":
                changed[:, 1] = torch.randn_like(changed[:, 1])
            assert torch.equal(a, plan(grid, changed))
            h = w.clone()
            h[:, 0] = h[:, 0].roll(1, 0)
            assert not torch.equal(a, plan(grid, h))
            if arm == "C":
                other = w.clone()
                other[:, 1] = other[:, 1].roll(1, 0)
                assert not torch.equal(a, plan(grid, other))
                assert torch.equal(router.forward(w)[:, :64:2], router.forward(other)[:, :64:2])
        else:
            mid = w.clone()
            mid[:, 7] = mid[:, 7].roll(1, 0)
            assert not torch.equal(a, plan(grid, mid))
            if arm == "A":
                vlm = net.flow.vlm_with_expert
                vlm.readout = router.base
                try:
                    assert torch.equal(a, plan(grid, w))
                finally:
                    vlm.readout = router
    return worst


def accept(args):
    import torch
    from action_periods import validate_rows
    from readouts import ADAPTER
    from fit_readouts import fit
    import cadence
    from traces import save_once

    work = args.scratch.resolve()
    assert work.is_relative_to(Path("/dev/shm")) and not work.is_symlink()
    folder = work / f"accept-{args.arm}-{args.seed}"
    folder.mkdir()
    q, tr, actor, data, spec, router = build(
        args.fresh, args.taps, args.arm, args.seed, 0, "0" * 64
    )
    worst = controls(q, actor, data, router, args.arm)
    print("Routing and replay OK", args.arm, worst, flush=True)

    def train():
        return fit(
            folder,
            actor.net,
            data,
            actor,
            spec,
            q,
            tr,
            lambda: None,
            validate_rows,
            args.fresh,
            None,
            proof_only=True,
        )

    sha, opt = train()
    assert torch.isfinite(router.delta).all() and torch.count_nonzero(router.delta)
    del opt
    import paired_train

    assert ADAPTER in paired_train.saved_state(actor.net)
    out = dict(
        arm=args.arm,
        seed=args.seed,
        initial=spec["initial"],
        step2=sha,
        replay=read(folder / "restart.json")["replayed"],
        delta=float(router.delta.detach().norm()),
        relative_error=worst,
        stream=read(folder / "curve.json")[-1]["stream"],
    )
    if not args.skip_rollout:
        actor.net.eval()
        pool = q.Pool(3)
        try:
            bank = next(cadence.base_draws(1000, actor.pm.device))
            rows, stamp, trace = cadence.block(pool, actor, 1000, bank, False, lambda: None)
        finally:
            pool.close()
        save_once(folder / "example.npz", **trace)
        assert cadence.decode(trace, trace["replans"]) == rows
        out.update(
            episodes=len(rows),
            start=stamp["start_sha"],
            bank=stamp["base_stream"],
            first_noise=stamp["first_noise_sha"],
            commands=sum(r["steps"] for r in rows),
        )
    q.tower.atomic(folder / "passed.json", out)
    print("Verified", out, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for acceptance")
    p = argparse.ArgumentParser()
    for name in ("fresh", "taps", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int, choices=(1000, 2000))
    p.add_argument("--skip-rollout", action="store_true")
    accept(p.parse_args())
