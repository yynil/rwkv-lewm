"""Train-only calibration, physical rollouts and paired closed-loop controls."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import offline
import planning as plan
import torch
import validation
from engine import pixels
from intact_models import ARMS, LONG, ROOT, RUN, IntentModel
from pair import atomic, writejson

CASES = ROOT.parent / "intact/results/pusht_cases.json"
PRIMARY = {a: "carry" if a in LONG else "slide" for a in ARMS}
METRICS = ["success", "min_distance", "spearman", "regret"]


def read(p):
    return json.loads(p.read_text())


def load(name, epoch=10):
    m = IntentModel(name.startswith("I-R"), "cuda")
    m.load_state_dict(
        torch.load(RUN / f"cal-{epoch:02}-{name}.pt", map_location="cpu", weights_only=True)
    )
    return m.eval()


def observe(m, mode, past, z, a):
    """Advance with exactly one executed action block, return the pre-BN readout."""
    zs, ac = z[:, None], a[:, None]
    if mode == "carry":
        y, s = m.dynamics(zs, past, cond=m.action_encoder(ac))
        return y[:, 0], s
    if mode == "slide" and past is not None:
        zs, ac = [torch.cat([v, w], 1) for v, w in zip(past, (zs, ac))]
    y = m.dynamics(zs, cond=m.action_encoder(ac))[0][:, -1]
    return y, (zs[:, -2:], ac[:, -2:]) if mode == "slide" else None


@torch.inference_mode()
def control(
    m, mode, d, tasks, controller, seed, u=None, true=None, ns=300, iters=30, elite=30, turns=10
):
    assert controller in ("direct", "cem") and not m.training
    device = next(m.parameters()).device
    b = len(tasks)
    envs, history, goals = [], [], []
    for task in tasks:
        i = task["index"]
        e, frames = plan.setup(d, i)
        np.testing.assert_allclose(e._get_obs(), task["start"], atol=1e-6)
        e._set_goal_state(np.asarray(task["goal"]))
        ref, _ = plan.setup(d, i)
        for a in d.raw[i : i + 25].clip(-1, 1):
            ref.step(a)
        np.testing.assert_allclose(ref._get_obs(), task["goal"], atol=1e-6)
        goals.append(ref.render().copy())
        ref.close()
        history.append(frames)
        envs.append(e)

    def obs(frames):
        inp = pixels(torch.from_numpy(np.stack(frames)), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = m._encoder_forward(inp).float()
        return m.projector(h)

    ii = np.asarray([t["index"] for t in tasks])
    goal = obs(goals)
    past = None
    mu, sd = plan.stats(d)
    for j in range(2):
        x = obs([f[j] for f in history])
        prev = torch.as_tensor(
            d.action[ii[:, None] - 10 + 5 * j + np.arange(5)], device=device
        ).reshape(b, 10)
        mem, past = observe(m, mode, past, x, prev)
    rows = [
        dict(
            index=t["index"],
            family=t["family"],
            success=False,
            first_hit=None,
            min_distance=plan.distance(e._get_obs(), e.goal_state),
        )
        for t, e in zip(tasks, envs)
    ]
    hashes = []
    for r in range(turns):
        x = obs([e.render().copy() for e in envs])
        if r == 0 and u is not None:
            model = plan.Cost(m, mode, past, x, goal, d)
            scores = model.get_cost({}, torch.as_tensor(u, device=device)).cpu().numpy()
            assert np.isfinite(scores).all()
            for row, sc, gt in zip(rows, scores, true):
                row.update(plan.quality(sc, gt))
        if controller == "direct":
            a = (
                m.act(x, goal, prev, mem if mode != "reset" else torch.zeros_like(mem)) * sd + mu
            ).clamp(-1, 1)
        else:
            model = plan.Cost(m, mode, past, x, goal, d)
            solver = plan.CEMSolver(
                model,
                batch_size=b,
                num_samples=ns,
                var_scale=1.0,
                n_steps=iters,
                topk=elite,
                device=str(device),
                seed=seed + 1000 * r,
            )
            solver.configure(
                action_space=plan.Box(-1.0, 1.0, shape=(b, 2), dtype=np.float32),
                n_envs=b,
                config=SimpleNamespace(horizon=5, action_block=5),
            )
            a = model.raw(solver.solve({})["actions"].to(device))[:, 0]
            hashes.append(model.first)
        assert a.shape == (b, 10) and torch.isfinite(a).all()
        prev = (a - mu) / sd
        mem, past = observe(m, mode, past, x, prev)
        for e, block, row in zip(envs, a.cpu().numpy(), rows):
            if row["success"]:
                continue
            for primitive, act in enumerate(block.reshape(-1, 2)):
                state, _, hit, _, _ = e.step(act)
                dist = plan.distance(state["state"], e.goal_state)
                row["min_distance"] = min(row["min_distance"], dist)
                if hit:
                    row.update(success=True, first_hit=5 * r + primitive + 1)
                    break
    for e in envs:
        e.close()
    return dict(rows=rows, noise=hashes)


def cases(d):
    tasks = read(CASES)
    assert len(tasks) == 111 and len(set(t["family"] for t in tasks)) == 37
    assert all(
        d.ids[t["index"]] in d.episodes["val"] and d.family[d.ids[t["index"]]] == t["family"]
        for t in tasks
    )
    return tasks


def means(rows):
    return {
        k: float(np.mean(v)) if (v := [r[k] for r in rows if r.get(k) is not None]) else None
        for k in METRICS
    }


@torch.no_grad()
def validate(d, p, epoch):
    # Overrides live only in this process. No writes to phase2.
    with patch.multiple(validation, RUN=RUN, ARMS=ARMS):
        validation.validate(d, p, epoch)
    tasks = cases(d)
    for a in ARMS:
        path = RUN / f"direct-{epoch:02}-{a}.json"
        if path.exists():
            continue
        m = load(a, epoch)
        rows = []
        for j in range(0, len(tasks), 16):
            rows += control(m, PRIMARY[a], d, tasks[j : j + 16], "direct", 4001 + j)["rows"]
        writejson(path, dict(mode=PRIMARY[a], means=means(rows), rows=rows))
        del m


def contrasts():
    pairs = [
        ("I-RS-slide", "I-TS-slide"),
        ("I-RSF-carry", "I-RS-slide"),
        ("I-RS8-carry", "I-RSF-carry"),
        ("I-RSF-carry", "I-TS-slide"),
        ("I-RS8-carry", "I-RS-slide"),
    ]
    for a in ARMS:
        if not a.startswith("I-R"):
            continue
        pairs.extend((a + "-carry", a + "-" + b) for b in ["slide", "reset"])
    return pairs


def ci(delta, rng):
    a = np.asarray(delta, dtype=float)
    if not len(a):
        return None
    boot = rng.choice(a, size=(5000, len(a))).mean(1)
    return dict(
        families=len(a), mean=float(a.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist()
    )


def paired(results, pairs):
    rng = np.random.default_rng(1894)
    report = {}
    for a, b in pairs:
        r = report[a + " minus " + b] = {}
        for key in METRICS:
            by = {}
            for x, y in zip(results[a], results[b], strict=True):
                assert (x["index"], x["family"]) == (y["index"], y["family"])
                if x.get(key) is not None and y.get(key) is not None:
                    by.setdefault(x["family"], []).append(float(x[key]) - float(y[key]))
            if by:
                r[key] = ci([np.mean(v) for v in by.values()], rng)
    return report


def paired_offline():
    rng = np.random.default_rng(601)
    report = {}
    for a, b in contrasts():
        x, y = (read(RUN / f"offline-{k}.json") for k in (a, b))
        r = report[a + " minus " + b] = {}
        for h in ["1", "3", "5", "10"]:
            f, g = x[h]["by_family"], y[h]["by_family"]
            assert f.keys() == g.keys()
            delta = np.array([np.subtract(f[k], g[k]) for k in f])
            names = ["mse", "persistence", "agent_px", "block_px", "angle_deg", "velocity"]
            r[h] = {key: ci(v, rng) for key, v in zip(names, delta.T, strict=True)}
            r[h]["relative"] = ci(
                [f[k][0] / f[k][1] - g[k][0] / g[k][1] for k in f if min(f[k][1], g[k][1]) > 0], rng
            )
    writejson(RUN / "paired-offline.json", report)


def final(d):
    with patch.multiple(offline, RUN=RUN, ARMS=ARMS, load=load):
        offline.main()
    paired_offline()
    tasks = cases(d)
    root = RUN / "controllers"
    root.mkdir(exist_ok=True)
    writejson(root / "tasks.json", tasks)
    path = root / "ranking.npz"
    if not path.exists():
        u, true = plan.diagnostic(d, tasks)
        atomic(path, lambda f: np.savez(f, u=u, true=true))
    with np.load(path) as data:
        u, true = data["u"], data["true"]
    results, shared = {}, {}
    for controller in ["direct", "cem"]:
        for a in ARMS:
            m = load(a)
            for mode in offline.modes(m):
                key = controller + "/" + a + "-" + mode
                rows = results[key] = []
                for j in range(0, len(tasks), 4):
                    path = root / f"{controller}-{a}-{mode}-{j:03}.json"
                    if not path.exists():
                        rank = (
                            (u[j : j + 4], true[j : j + 4]) if controller == "cem" else (None, None)
                        )
                        writejson(
                            path, control(m, mode, d, tasks[j : j + 4], controller, 4001 + j, *rank)
                        )
                    out = read(path)
                    if controller == "cem":
                        assert len(out["noise"]) == 10 and all(out["noise"])
                        assert shared.setdefault(j, out["noise"]) == out["noise"]
                    rows += out["rows"]
                assert [r["index"] for r in rows] == [t["index"] for t in tasks]
                print(key, means(rows))
            del m
    pairs = [(c + "/" + a, c + "/" + b) for a, b in contrasts() for c in ("direct", "cem")]
    pairs += [(k, k.replace("cem/", "direct/")) for k in results if k.startswith("cem/")]
    writejson(
        RUN / "controllers.json",
        dict(
            n=len(tasks),
            means={k: means(v) for k, v in results.items()},
            paired=paired(results, pairs),
        ),
    )
