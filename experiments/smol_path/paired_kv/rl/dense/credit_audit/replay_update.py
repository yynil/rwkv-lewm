"""Read-only, paired one-update experiment. Requires private trainer, traces and checkpoints."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# isort: split
import paired_train as tr
from models import SimulatorActor, create, front, q

# isort: split
import rl_policy as rl
import rl_state
import study20 as st
from update import attach_prior


def build():
    tr.torch = torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    q.check()
    st.seed_current(1000)
    world = q.World()
    net = create(world)["Hybrid"].eval()
    actor = SimulatorActor(world, front.Front())
    actor.net = net
    return actor


@torch.no_grad()
def reconstruct(actor, trace):
    n = rl.BATCH
    rgb, agent, action, lengths = (trace[k] for k in ("rgb", "agent", "action", "lengths"))
    count = trace["count"]
    base = np.r_[0, np.cumsum(lengths + 1)[:-1]]
    ab = base - np.arange(n)
    actor.reset(n, False, int(trace["seeds"][0]))
    past, states, d = [None] * 5, [None] * 5, []
    features = []
    for t in range(int(lengths.max())):
        ix = base + np.minimum(t, lengths)
        phase = t % 5
        v = actor.front(torch.from_numpy(rgb[ix]))
        z = actor.world.encode(v)[1]
        if t >= 5:
            u = torch.as_tensor(np.stack(d, 1), device="cuda", dtype=torch.float32)
            _, states[phase] = actor.world.step(past[phase], states[phase], u)
        past[phase] = z
        if t % rl.EXEC == 0:
            p = (
                torch.as_tensor(agent[ix], device="cuda", dtype=torch.float32) - actor.pm
            ) / actor.ps
            features.append((v, actor.query(z, states[phase]), p))
        a = action[ab + np.minimum(t, lengths - 1)]
        d = (d + [np.where((lengths > t + 1)[:, None], (a - agent[ix]).astype(np.float32), 0.0)])[
            -5:
        ]
    batch = {
        key: torch.stack(x)
        for key, x in zip(("v", "w", "p"), zip(*features, strict=True), strict=True)
    }
    batch.update(
        {
            k: torch.as_tensor(trace[s], device="cuda")
            for k, s in (
                ("count", "count"),
                ("eps", "eps"),
                ("mu", "mu"),
                ("act", "sampled"),
                ("reward", "binary"),
            )
        }
    )
    assert np.array_equal(count.sum(0), lengths)
    return batch


@torch.no_grad()
def probe(learner, b, seed):
    plans, scores = [], []
    for t in range(len(b["v"])):
        args = [b[key][t] for key in ("v", "w", "p")]
        plans.append(learner.net.plan(*args, b["eps"][t])[:, : rl.EXEC])
        scores.append(
            torch.stack(
                [
                    rl.flow_score(
                        learner.net,
                        *args,
                        b["act"][t],
                        b["count"][t],
                        *rl.probes(seed + offset, 49, t, "cuda"),
                    )
                    for offset in (0, 3000)
                ]
            )
        )
    return torch.stack(plans), torch.stack(scores, dim=1)


def cos(x, y):
    return (torch.dot(x, y) / (x.norm() * y.norm())).item()


def run(root, actor, name):
    source = root / "parents" / name
    meta = root / "live" / name
    ck = source / "step-00048.pt"
    spec = json.loads((meta / "spec.json").read_text())
    seed = spec["seed"]
    learner = rl.Learner(actor, spec["method"], seed)
    path = source / "round-00049.npz"
    z = dict(np.load(root / "events" / f"{name}_49.npz"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == str(z["trajectory_sha"])
    raw = dict(np.load(path))
    for k in ("policy_sha", "state", "count", "seeds", "binary", "commands"):
        np.testing.assert_array_equal(raw[k], z[k])
    assert str(z["policy_sha"]) == json.loads((meta / "eval-00048.json").read_text())["sha"]
    batch = reconstruct(actor, raw)
    mask = batch["count"] > 0
    valid = torch.arange(8, device="cuda") < batch["count"][..., None]
    phi = torch.as_tensor(z["baseline"], dtype=torch.float32, device="cuda")
    ref = torch.as_tensor(z["pre_update"], dtype=torch.float32, device="cuda")
    initial = torch.load(ck, weights_only=True, map_location="cpu", mmap=True)["master"]
    start = torch.cat([t.view(-1) for t in initial.values()]).cuda()
    out = {}
    print(name, "features ready", time.strftime("%T"))
    for l in (95, 80, 50):
        rows, sha = rl_state.restore(ck, spec, learner, tr)
        assert len(rows) == 48 and str(z["policy_sha"]) == sha
        rl.GAE_LAMBDA = l / 100.0
        with torch.no_grad():
            pred = (
                learner.value(
                    batch["v"], batch["w"], batch["p"], rl.remaining_budget(batch["count"])
                )
                + phi
            )
            adv = rl.gae(batch["reward"], pred, mask)[0]
            if l == 95:
                mu, old = probe(learner, batch, seed)
                err = (mu - batch["mu"])[valid]
                pe = (pred - ref)[mask]
                ae = (adv - torch.as_tensor(z["advantage"], device="cuda"))[mask]
                print(
                    "rebuild: mu, P, A rms/max",
                    [
                        (float(x.square().mean().sqrt()), float(x.abs().max()))
                        for x in (err, pe, ae)
                    ],
                )
                assert (
                    err.square().mean().sqrt() < 0.02
                    and pe.abs().max() < 0.01
                    and ae.abs().max() < 0.05
                )
                out.update(
                    mu_error=err.cpu().numpy(), p_error=pe.cpu().numpy(), adv_error=ae.cpu().numpy()
                )
        snap = []
        optimize = learner.optimize

        def record(snap=snap, optimize=optimize):
            if not snap:
                snap.append(
                    torch.cat(
                        [p.grad.detach().float().reshape(-1) for p in learner.params.values()]
                    )
                )
            return optimize()

        learner.optimize = record
        handle = attach_prior(learner.value, phi)
        try:
            stats = learner.train(batch, 49, lambda: None)
        finally:
            handle.remove()
            learner.optimize = optimize
        g = snap.pop()
        delta = torch.cat([t.detach().view(-1) for t in learner.master.values()]) - start
        if l == 95:
            g95, d95 = g, delta
        post, new = probe(learner, batch, seed)
        diff = post - mu
        actual = diff * actor.ad
        # A paired, same-flow-noise distance to the logged noisy action. Not the FPO loss.
        dist = ((batch["act"] - mu).square() - (batch["act"] - post).square()).sum(-1)
        dist = (dist * valid).sum(-1) / (2 * rl.SIGMA**2)
        assert all(torch.isfinite(x).all() for x in (g, delta, dist, new, post))
        record_row = {
            "gradient_cos": cos(g95, g),
            "step_cos": cos(d95, delta),
            "step_norm": float(delta.norm()),
            "descent_cos": -cos(g, delta),
            "grad_norm": float(g.norm()),
            "clip2": stats["epochs"][1]["clip"],
            "px_rms": float(actual[valid].square().mean().sqrt()),
        }
        print(name, l, time.strftime("%T"), record_row)
        values = {
            "adv": adv,
            "score": (new - old)[0],
            "unseen": (new - old)[1],
            "distance": dist,
            "move": actual[valid],
        }
        for k, x in values.items():
            out[f"{k}_{l}"] = x.cpu().numpy()
        for k, x in record_row.items():
            out[f"{k}_{l}"] = x
        np.savez(root / "eval" / f"{name}.npz", **out)
    print("done", name)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    actor = build()
    print(torch.cuda.get_device_name(), time.strftime("%T"))
    for name in sys.argv[2:] or ("D-2000", "Drep-2000", "D-1000", "Drep-1000"):
        run(root, actor, name)
