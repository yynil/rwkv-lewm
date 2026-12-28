"""Full expert validation, train-only calibration, length curves and paired physical control."""

import copy
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import validation as val
import evaluation as control
import extrapolate as ex
import frozen
from bank import BANK, sha, PushT
from curriculum import RUN, hm, make_batch, read
from metrics import moments, spectrum
from pair import atomic, writejson
from windows import digest
from long_grid import POINTS

OUT = RUN / "evaluation"
STAGES = ((3, "64"), (6, "128"), (10, "256"))


def progress(**row):
    writejson(OUT / "progress.json", row)
    print(row, flush=True)


def calibration(d, m, train):
    rng = np.random.default_rng(9943)
    ids = rng.choice(len(train), 128, replace=False) * 256 + rng.integers(0, 4, 128) * 64
    sample = make_batch(d, train, ids, 64, 0)
    h = torch.cat([val.images(m, x.numpy()) for x in sample.pixels.split(128)])
    actions = sample.actions.cuda().view(64, 128, 10).transpose(0, 1)
    phys = []
    for i in ids:
        idx, start = divmod(int(i), 256)
        with np.load(BANK / "train" / train[idx]["file"]) as p:
            phys.append(p["phys"][start : start + 65])
    target = frozen.physical(SimpleNamespace(phys=np.stack(phys)), slice(None))
    assert target.shape == (128, 65, 8)
    return h, actions, target, digest(ids)


def probe(m, cal, fit=False):
    h, u, target, _ = cal
    if fit:
        val.bnfit(m.projector, h)
    z = m.projector(h).view(65, 128, 192).transpose(0, 1)
    y = torch.cat(
        [
            m.dynamics(x[:, :-1], cond=m.action_encoder(a))[0]
            for x, a in zip(z.split(8), u.split(8), strict=True)
        ]
    )
    if fit:
        val.bnfit(m.pred_proj, y.flatten(0, 1))
    return z, y, target


@torch.no_grad()
def validate(d, p, epoch, train):
    valid = d.splits["val"]
    idx = np.flatnonzero(np.isin(d.ids, d.episodes["val"]))
    assert len(valid) == 396021
    tasks = control.cases(d)
    for arm, model in zip(hm.ARMS, p.models, strict=True):
        files = [RUN / f"val-{epoch:02}-{arm}-{bn}.json" for bn in ("raw", "cal")]
        weights = RUN / f"cal-{epoch:02}-{arm}.pt"
        direct = RUN / f"direct-{epoch:02}-{arm}.json"
        if all(f.is_file() for f in [*files, weights, direct]):
            continue
        m = copy.deepcopy(model).eval()
        h = val.encode(m, d, idx)
        cal = calibration(d, m, train)
        hs = spectrum(moments(h))
        for bn, file in zip(("raw", "cal"), files):
            tz, _, target = probe(m, cal, fit=bn == "cal")
            z = val.lookup(m, d, h, idx)
            reader = val.ridge(
                tz.flatten(0, 1), torch.as_tensor(target, device="cuda").flatten(0, 1)
            )
            row = dict(
                arm=arm,
                epoch=epoch,
                bn=bn,
                H=hs,
                Z=spectrum(moments(z[val.gpu(idx)])),
                train_probe_hash=cal[-1],
                calibration_transitions=8192,
                slide=val.slide(m, d, z, valid, reader),
                carry=val.streaming(m, d, z, valid, reader),
            )
            assert row["slide"]["n"] == row["carry"]["n"] == len(valid)
            writejson(file, row)
            del z
        del h, cal
        atomic(weights, lambda f, net=m: torch.save(net.state_dict(), f))
        rows = []
        for j in range(0, 111, 16):
            rows += control.control(m, "carry", d, tasks[j : j + 16], "direct", 4001 + j)["rows"]
        assert len(rows) == 111
        writejson(direct, dict(mode="carry", means=control.means(rows), rows=rows))
        print("validated", epoch, arm, row["carry"]["mse"], control.means(rows), flush=True)
        del m


@torch.no_grad()
def extrapolate(d, manifests):
    test = manifests["test"]
    assert len(test) == 111
    with patch.object(ex, "STEPS", 512):
        family, actions, phys = ex.bank(d, test, BANK / "test")
    assert actions.shape == (111, 512, 10)
    assert np.unique(family).size == 37
    for epoch, stage in STAGES:
        for arm in hm.ARMS:
            key = f"{stage}-{arm}"
            progress(stage="512-step extrapolation", model=key)
            w = RUN / f"cal-{epoch:02}-{arm}.pt"
            spec = dict(weights=sha(w), paths=sha(BANK / "test/manifest.json"), cap=stage, arm=arm)
            meta = OUT / (key + ".json")
            file = OUT / (key + ".npz")
            if meta.exists():
                assert read(meta)["spec"] == spec and read(meta)["hash"] == sha(file)
                continue
            m = frozen.load_model(w, arm, "cuda")
            before = frozen.fingerprint(m)
            cal = calibration(d, m, manifests["train"])
            z, y, target = probe(m, cal)

            def fit(q, v):
                return frozen.ridge(q.flatten(0, 1).cpu().numpy(), v.reshape(-1, 8))

            reader = fit(z, target)
            current = (
                fit(torch.cat((z[:, 1:], y), 2), target[:, 1:]),
                fit(z[:, 1:], target[:, 1:]),
            )
            zs = ex.encode_bank(m, "cuda", test, BANK / "test")
            assert zs.shape == (111, 513, 192)
            metrics = ex.measure(m, zs, ex.tensor(actions, "cuda"), phys, reader, current, POINTS)
            assert frozen.fingerprint(m) == before
            atomic(file, lambda f, data=metrics: np.savez(f, family=family, **data))
            writejson(meta, dict(spec=spec, hash=sha(file), probe_train=cal[-1], n=111, steps=512))
            del m, cal, zs, metrics


def comparisons(keys):
    return [
        (f"{k}/{a}", f"{k}/{b}")
        for k in keys
        for a, b in [("RWKV", "Full"), ("Hybrid", "Full"), ("Hybrid", "RWKV")]
    ]


@torch.no_grad()
def short_control(d):
    tasks = control.cases(d)
    directory = OUT / "closed"
    directory.mkdir(exist_ok=True)
    ranking = directory / "ranking.npz"
    if not ranking.exists():
        u, truth = control.plan.diagnostic(d, tasks)
        atomic(ranking, lambda f: np.savez(f, u=u, truth=truth))
    with np.load(ranking) as arr:
        u, truth = arr["u"], arr["truth"]
    results, shared = {}, {}
    for arm in hm.ARMS:
        w = RUN / f"cal-10-{arm}.pt"
        model = frozen.load_model(w, arm, "cuda")
        for kind in ("direct", "cem"):
            key = f"{kind}/{arm}"
            rows = results[key] = []
            for j in range(0, len(tasks), 4):
                dest = directory / f"{kind}-{arm}-{j:03}.json"
                if not dest.exists():
                    progress(stage=kind, arm=arm, case=j)
                    rank = (u[j : j + 4], truth[j : j + 4]) if kind == "cem" else (None, None)
                    output = control.control(
                        model, "carry", d, tasks[j : j + 4], kind, 4001 + j, *rank
                    )
                    writejson(dest, output)
                output = read(dest)
                if kind == "cem":
                    noise = output["noise"]
                    assert len(noise) == 10 and all(noise) and shared.setdefault(j, noise) == noise
                rows += output["rows"]
            assert [r["index"] for r in rows] == [t["index"] for t in tasks]
        del model
    pairs = comparisons(["direct", "cem"]) + [(f"cem/{a}", f"direct/{a}") for a in hm.ARMS]
    writejson(
        OUT / "controllers.json",
        dict(
            n=111,
            means={k: control.means(v) for k, v in results.items()},
            paired=control.paired(results, pairs),
        ),
    )


@torch.no_grad()
def distant_batch(d, m, items, mode, dev="cuda", limit=512):
    """Closed loop from the bank initial condition to the image at its 512th step."""
    envs = []
    goals = []
    rows = []
    for r in items:
        with np.load(BANK / "test" / r["file"]) as path:
            first, goal = path["phys"][[0, -1]]
            goals.append(path["pixels"][-1].copy())
        env = PushT(with_target=True)
        env.reset(
            seed=r["seed"] + r["attempt"],
            options=dict(variation=[], state=d.phys[r["start"]].copy(), goal_state=goal),
        )
        np.testing.assert_allclose(first, env._get_obs(), atol=1e-6)
        rows.append(
            dict(
                index=r["start"],
                family=r["family"],
                success=False,
                first_hit=None,
                steps=0,
                min_distance=control.plan.distance(first, goal),
                out_of_bounds=False,
            )
        )
        envs.append(env)
    try:
        mu, sd = [
            torch.tensor(d.info["action_" + k], device=dev).repeat(5) for k in ("mean", "std")
        ]
        before = (-mu / sd).expand(len(items), -1)
        target = frozen.image(m, np.stack(goals), dev)[1]
        past = None
        mem = target.new_zeros(target.shape)
        for step in range(limit):
            if all(r["success"] or r["out_of_bounds"] for r in rows):
                break
            img = np.stack([e.render().copy() for e in envs])
            z = frozen.image(m, img, dev)[1]
            action = (m.act(z, target, before, mem) * sd + mu).clamp(-1, 1)
            assert torch.isfinite(action).all()
            before = (action - mu) / sd
            if mode == "carry":
                mem, past = control.observe(m, mode, past, z, before)
            for row, e, block in zip(rows, envs, action.cpu().numpy()):
                if row["success"] or row["out_of_bounds"]:
                    continue
                for a in block.reshape(5, 2):
                    obs, _, hit, trunc, _ = e.step(a)
                    q = obs["state"]
                    assert np.isfinite(q).all() and not trunc
                    row["steps"] += 1
                    row["min_distance"] = min(
                        row["min_distance"], control.plan.distance(q, e.goal_state)
                    )
                    if hit:
                        row.update(success=True, first_hit=row["steps"])
                        break
                    if np.any((q[:4] < 0) | (q[:4] > 512)):
                        row["out_of_bounds"] = True
                        break
        return rows
    finally:
        for e in envs:
            e.close()


def distant(d, test):
    directory = OUT / "distant"
    directory.mkdir(exist_ok=True)
    results = {}
    for arm in hm.ARMS:
        m = frozen.load_model(RUN / f"cal-10-{arm}.pt", arm, "cuda")
        for mode in ("carry", "reset"):
            rows = results[f"{mode}/{arm}"] = []
            for i in range(0, 111, 16):
                file = directory / f"{arm}-{mode}-{i}.json"
                if not file.exists():
                    progress(stage="distant control", arm=arm, mode=mode, case=i)
                    writejson(file, distant_batch(d, m, test[i : i + 16], mode))
                rows += read(file)
            assert [x["index"] for x in rows] == [t["start"] for t in test]
        del m
    pairs = comparisons(["carry", "reset"]) + [(f"carry/{a}", f"reset/{a}") for a in hm.ARMS]
    writejson(
        OUT / "distant.json",
        dict(
            n=111,
            steps=512,
            means={k: control.means(r) for k, r in results.items()},
            failures_outside={k: sum(q["out_of_bounds"] for q in r) for k, r in results.items()},
            paired=control.paired(results, pairs),
        ),
    )


def final(d, manifests):
    OUT.mkdir(exist_ok=True)
    extrapolate(d, manifests)
    short_control(d)
    distant(d, manifests["test"])
    progress(stage="scored", models=9)
