"""Paired closed-loop studies with full physical histories and independent per-scene plan ages."""

import hashlib
import time

import numpy as np
import torch
from action_periods import digest, validate_rows
from timing import CLOCK, RULE, outcome, refresh, summary
from traces import TracePool, save_once


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_draws(first, device):
    # Exact shape, order and RNG of study20, including all slots after early termination.
    gen = torch.Generator(device=device).manual_seed(first)
    for _ in range(10):
        yield torch.stack(
            [
                torch.normal(mean=0.0, std=1.0, size=(10, 50, 32), device=device, generator=gen)
                for _ in range(38)
            ]
        )


def panel_noise(start, t, bank):
    if t % 8 == 0:
        return bank[t // 8]
    g = torch.Generator(device=bank.device).manual_seed(337_000_000 + start * 300 + t)
    return torch.randn((10, 50, 32), device=bank.device, generator=g)


def decode(trace, when, validate=validate_rows):
    rows = []
    k = 0
    for j, (seed, n, ok) in enumerate(
        zip(trace["seeds"], trace["lengths"], trace["hit"], strict=True)
    ):
        n = int(n)
        s = trace["state"][k + j : k + j + n + 1]
        a = trace["action"][k : k + n]
        assert not when[j, n:].any()
        row = {
            "seed": int(seed),
            "steps": n,
            "success": bool(ok),
            "coverage": float(trace["coverage"][k : k + n].max()),
            "outside": int(((a < 0) | (a > 512)).any(-1).sum()),
        }
        rows.append(dict(**row, **outcome(s, bool(ok), when[j, :n])))
        k += n
    assert k == len(trace["action"])
    validate(rows, trace["seeds"])
    return rows


@torch.no_grad()
def block(pool, actor, begin, bank, adaptive, stop):
    assert actor.net.hybrid and not actor.net.training
    env = TracePool(pool)
    n = 10
    idx = np.arange(n)
    obs, _ = env.call("reset", idx + begin)
    stamp = {
        "start_sha": digest(obs[0], obs[1]),
        "first_noise_sha": digest(bank[0].cpu().numpy()),
        "base_stream": digest(bank.cpu().numpy()),
    }
    actor.reset(n, False, 87005 + begin - 1000)
    when = np.zeros((n, CLOCK), bool)
    alive = np.ones(n, bool)
    last = np.full(n, -8)
    d = []
    past = [None] * 5
    states = [None] * 5
    device = actor.pm.device
    plans = None
    for t in range(CLOCK):
        if t % 8 == 0:
            stop()
        phase = t % 5
        v = actor.front(torch.from_numpy(obs[0]))
        z = actor.world.encode(v)[1]
        if t >= 5:
            offsets = torch.as_tensor(np.stack(d, 1), device=device, dtype=torch.float32)
            _, states[phase] = actor.world.step(past[phase], states[phase], offsets)
        past[phase] = z
        due = refresh(t, alive, last, obs[0], obs[1], adaptive)
        if due.any():
            # Keep the original numerical batch shape even if only one environment replans.
            p = (torch.as_tensor(obs[1], device=device, dtype=torch.float32) - actor.pm) / actor.ps
            w = actor.query(z, states[phase])
            eps = panel_noise(begin, t, bank)
            fresh = (actor.net.plan(v, w, p, eps) * actor.ad + actor.am).cpu().numpy()
            assert np.isfinite(fresh).all() and fresh.shape == (n, 50, 2)
            if t == 0:
                assert due.all()
                stamp["first_plan_sha"] = digest(fresh)
                plans = fresh.copy()
            plans[due] = fresh[due]
            when[:, t] = due
            last[due] = t
        action = plans[idx, np.where(alive, t - last, 0)][:, None, :]
        obs, _ = env.call("step", action)
        taken, _, _, _, done = obs[6].T
        assert np.array_equal(taken, alive)
        alive = ~done.astype(bool)
        if not alive.any():
            break
        d = (d + [np.where(alive[:, None], obs[5][:, 0], 0.0)])[-5:]
    assert not alive.any()
    trace = env.finish(pixels=True)
    rows = decode(trace, when)
    stamp["calls"] = int(when.any(0).sum())
    return rows, stamp, dict(**trace, replans=when)


def check_match(a, b, same_policy=True, same_actions=False):
    keys = ["start_sha", "first_noise_sha"]
    if same_policy:
        keys.append("first_plan_sha")
    for x, y in zip(a["blocks"], b["blocks"], strict=True):
        assert all(x[k] == y[k] for k in keys)
        if "base_stream" in y:
            assert x["base_stream"] == y["base_stream"]
    assert [x["seed"] for x in a["rows"]] == [x["seed"] for x in b["rows"]]
    if same_actions:
        assert a["sha"] == b["sha"]
        for x, y in zip(a["rows"], b["rows"], strict=True):
            assert all(x[k] == y[k] for k in ("seed", "success", "steps", "outside"))
            assert abs(x["coverage"] - y["coverage"]) < 1e-9


def verify_eval(r, folder, spec, j, weight, first, adaptive, deep=True):
    assert (r["spec"], r["step"], r["sha"], r["adaptive"], r["gate"]) == (
        spec,
        j,
        weight,
        adaptive,
        RULE,
    )
    validate_rows(r["rows"], range(first, first + 100))
    assert len(r["blocks"]) == 10 and r["metrics"] == summary(r["rows"])
    if deep:
        for i, item in enumerate(r["blocks"]):
            f = folder / "blocks" / f"{first}-{j:05}-{i}.npz"
            assert item["archive_sha"] == sha(f)
            with np.load(f) as z:
                assert str(z["weight"]) == weight and bool(z["adaptive"]) == adaptive
                assert str(z["base_stream"]) == item["base_stream"]
                data = {k: z[k] for k in ("action", "lengths", "hit", "seeds", "state", "coverage")}
                assert decode(data, z["replans"]) == r["rows"][10 * i : 10 * (i + 1)]


def evaluate(
    q,
    actor,
    net,
    folder,
    spec,
    step,
    weight,
    stop,
    status,
    validate,
    *,
    held=False,
    adaptive=False,
    match=None,
):
    import study20 as study

    assert net is actor.net
    tag = "new" if held else "eval"
    first = 73000 if held else 1000
    dest = folder / f"{tag}-{step:05}.json"
    folder.mkdir(parents=True, exist_ok=True)
    parts = folder / "blocks"
    parts.mkdir(exist_ok=True)

    def verify(r):
        verify_eval(r, folder, spec, step, weight, first, adaptive)
        assert q.summarize(r["rows"]) == r["summary"]
        if match is not None:
            check_match(r, match, True, not adaptive)

    if dest.exists():
        verify(q.read(dest))
        return
    status(tag, step, 0)
    net.eval()
    start = time.monotonic()
    before = study.cursors()
    rows = []
    blocks = []
    with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        pool = q.Pool(3)
        try:
            study.seed_current(first)
            for i, bank in enumerate(base_draws(first, actor.pm.device)):
                stop()
                head = first + 10 * i
                key = parts / f"{first}-{step:05}-{i}"
                raw = key.with_suffix(".npz")
                receipt = key.with_suffix(".json")
                if receipt.exists():
                    cache = q.read(receipt)
                    assert (cache["weight"], cache["adaptive"], cache["spec"]) == (
                        weight,
                        adaptive,
                        spec,
                    )
                    x, b = cache["rows"], cache["stamp"]
                    assert b["base_stream"] == digest(bank.cpu().numpy()) and b[
                        "archive_sha"
                    ] == sha(raw)
                else:
                    x, b, data = block(pool, actor, head, bank, adaptive, stop)
                    save_once(
                        raw, **data, weight=weight, adaptive=adaptive, base_stream=b["base_stream"]
                    )
                    b["archive_sha"] = sha(raw)
                    q.tower.atomic(
                        receipt,
                        {
                            "weight": weight,
                            "adaptive": adaptive,
                            "rows": x,
                            "stamp": b,
                            "spec": spec,
                        },
                    )
                validate(x, range(head, head + 10))
                if match is not None:
                    check_match(
                        {"blocks": [b], "rows": x, "sha": weight},
                        {
                            "blocks": [match["blocks"][i]],
                            "rows": match["rows"][10 * i : 10 * i + 10],
                            "sha": match["sha"],
                        },
                        True,
                        not adaptive,
                    )
                rows.extend(x)
                blocks.append(b)
                status(tag, step, len(rows))
        finally:
            pool.close()
    assert all(torch.equal(x, y) for x, y in zip(before, study.cursors(), strict=True))
    out = {
        "spec": spec,
        "step": step,
        "sha": weight,
        "adaptive": adaptive,
        "gate": RULE,
        "rows": rows,
        "blocks": blocks,
        "metrics": summary(rows),
        "summary": q.summarize(rows),
        "seconds": time.monotonic() - start,
    }
    verify(out)
    q.tower.atomic(dest, out)
    verify(q.read(dest))
    print(folder.name, tag, step, out["metrics"], flush=True)


class Study:
    """Keep the archived trainer and its checkpoint schedule unchanged."""

    def __init__(self, study):
        self.seed_current = study.seed_current
        self.sync_link = study.sync_link
        self.evaluate = evaluate
