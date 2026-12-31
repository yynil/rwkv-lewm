"""Paired near-goal branches. Every period shares the actor, start, noise at coincident times, and step budget."""

import sys
import time

import numpy as np
from branchsim import BranchPool


def draw(items, h):
    # Noise keyed to the same start and simulation time, independent of the number of calls.
    return torch.as_tensor(
        np.stack(
            [
                np.random.default_rng([784229, x.scene, x.t + h, x.i]).standard_normal(
                    (50, 32), dtype=np.float32
                )
                for x in items
            ]
        ),
        device="cuda",
    )


def run(actor, name, items, bank, pool, mode, policy, prefix=None):
    K = 4 if mode == "first" else 2
    n = len(items)
    periods = [8, 4, 2, 8] if K == 4 else [8, 4]
    budget = 12 if mode == "mid" else 32
    if mode == "extend":
        assert prefix is not None and prefix.shape == (2, n, 8, 2)
    else:
        assert prefix is None
    pool.send("init", [(x.scene, x.a, x.s[-1], x.rgb[-1]) for x in items] * K)
    past = [bank["z"][:, i].cuda().repeat(K, 1) for i in range(5)]
    states = [
        tree_map(
            lambda x, i=i: x[:, i].cuda().contiguous().repeat(K, *([1] * (x.ndim - 2))),
            bank["state"],
        )
        for i in range(5)
    ]
    hist = [bank["d"][:, i].cuda().repeat(K, 1) for i in range(5)]
    rgb = np.stack([x.rgb[-1] for x in items] * K)
    pos = np.stack([x.p[-1] for x in items] * K)
    c = np.array([x.c for x in items] * K)
    done = np.zeros(n * K, bool)
    success = np.zeros(n * K, bool)
    first = np.zeros(n * K, int)
    high = c.copy()
    start = c.copy()
    actions = []
    cover = []
    valid = []
    eta = torch.as_tensor(
        np.stack(
            [
                np.random.default_rng([71911, x.scene, x.t, x.i]).standard_normal(
                    (budget, 2), dtype=np.float32
                )
                for x in items
            ]
        ),
        device="cuda",
    )
    plan = torch.zeros((K, n, 50, 2), device="cuda")
    prev = np.full(K, -1)
    if mode == "mid":
        # Original eight-step controller has four actions remaining.
        for i, r in enumerate(items):
            tail = r.tail[:4]
            plan[0, i, : len(tail)] = torch.as_tensor(tail, device="cuda")
        prev[0] = 0
    assert all(pool.get())
    for h in range(budget):
        phase = h % 5
        take = [
            k for k, period in enumerate(periods) if (h + (4 if mode == "mid" else 0)) % period == 0
        ]
        if h == 0 and K == 4:
            take = [0]
        if prefix is not None and h < 8:
            if h == 0:
                plan[:, :, :8] = torch.as_tensor(prefix, device="cuda")
                prev[:] = 0
            take = []
        v = actor.front(torch.from_numpy(rgb))
        z = actor.world.encode(v)[1]
        inp = torch.stack(hist, 1)
        _, states[phase] = actor.world.step(past[phase], states[phase], inp)
        past[phase] = z
        if take:
            index = torch.cat([torch.arange(i * n, (i + 1) * n, device="cuda") for i in take])
            p = (
                torch.as_tensor(pos, device="cuda", dtype=torch.float32)[index] - actor.pm
            ) / actor.ps
            q = actor.query(z[index], tree_map(lambda x, index=index: x[index], states[phase]))
            out = actor.net.plan(v[index], q, p, draw(items, h).repeat(len(take), 1, 1)).view(
                len(take), n, 50, 2
            )
            if h == 0 and K == 4:
                take = list(range(K))
                out = out.repeat(K, 1, 1, 1)
            for i, k in enumerate(take):
                target = out[i].clone()
                if k == 3:
                    target[:, :8] += 0.05 * eta[:, h : h + 8]
                plan[k] = target * actor.ad + actor.am
                prev[k] = h
        action = (
            torch.stack([plan[k, :, h - prev[k]] for k in range(K)]).reshape(-1, 2).cpu().numpy()
        )
        assert np.isfinite(action).all()
        if K == 4 and h < 2:
            assert np.array_equal(action[: n * 3], np.tile(action[:n], (3, 1)))
        offset = (action - pos).astype(np.float32)
        rgb, pos, c, hit, end = pool.step(action)
        if K == 4 and h < 2:
            np.testing.assert_allclose(c[: 3 * n], np.tile(c[:n], 3), rtol=0, atol=1e-10)
        actions.append(action)
        valid.append(~done)
        cover.append(c)
        assert not (done & hit).any()
        success |= hit
        first[hit] = h + 1
        high = np.maximum(high, c)
        done = end
        hist = hist[1:] + [torch.as_tensor(np.where(done[:, None], 0.0, offset), device="cuda")]
        if done.all():
            break

    def arr(x):
        return x.reshape(K, n)

    return {
        "policy": policy,
        "name": name,
        "mode": mode,
        "ids": np.array([x.eid for x in items]),
        "scene": np.array([x.scene for x in items]),
        "time": np.array([x.t for x in items]),
        "periods": periods,
        "start": arr(start),
        "hit": arr(success),
        "first": arr(first),
        "peak": arr(high),
        "end": arr(c),
        "cover": np.stack(cover, 1).reshape(K, n, -1),
        "active": np.stack(valid, 1).reshape(K, n, -1),
        "act": np.stack(actions, 1).reshape(K, n, -1, 2),
    }


def main(mode, names):
    pool = BranchPool(8)
    try:
        actor = actor_setup()
        for name in names:
            source, _, policy = name.partition("+")
            policy = policy or source
            load_actor(actor, policy)
            items = list(records(source, mode))
            bs = []
            for j in range(0, len(items), 16):
                f = W / "bank" / f"{mode}-{source}-{j}.pt"
                for attempt in range(450):
                    if f.is_file():
                        break
                    time.sleep(1)
                bs.append(torch.load(f, map_location="cpu", weights_only=True))
            assert [x for b in bs for x in b["ids"]] == [x.eid for x in items]
            packed = tree_map(
                lambda *xs: torch.cat(xs), *[{k: b[k] for k in ("state", "z", "d")} for b in bs]
            )
            for j in range(0, len(items), 24):
                path = W / "branch" / f"{mode}-{name}-{j:03d}.npz"
                if path.exists():
                    continue
                subset = items[j : j + 24]
                b = tree_map(lambda x, j=j: x[j : j + 24], packed)
                t0 = time.monotonic()
                result = run(actor, source, subset, b, pool, mode, policy)
                tmp = path.with_suffix(".tmp")
                with open(tmp, "xb") as f:
                    np.savez_compressed(f, **result)
                tmp.rename(path)
                print(
                    "branch",
                    mode,
                    name,
                    j,
                    len(subset),
                    result["hit"].sum(1),
                    round(time.monotonic() - t0, 1),
                    time.strftime("%T"),
                    flush=True,
                )
    finally:
        pool.close()


if __name__ == "__main__":
    from warm import W, actor_setup, load_actor, records, torch, tree_map

    (W / "branch").mkdir(exist_ok=True)
    with torch.no_grad():
        main(sys.argv[1], sys.argv[2:])
