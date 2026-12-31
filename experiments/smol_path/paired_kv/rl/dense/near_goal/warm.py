"""Build state from each recorded prefix up to the first nonterminal 8-step boundary at >=90%."""

import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import paired_train as tr
import torch
from models import SimulatorActor, create, front, q

# isort: split
import study20
from torch.utils._pytree import tree_map

W = Path(os.environ["W"])
F = Path(os.environ["F"])


def read(p):
    return json.loads(p.read_bytes())


tr.torch = torch
torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")
assert torch.cuda.is_available()


def actor_setup():
    import transformers

    assert transformers.__version__ == "5.22.2" and torch.__version__ == "2.11.0+cu130"
    q.check()
    study20.seed_current(1000)
    world = q.World()
    spec = read(F / "study2/Hybrid-1000/spec.json")
    assert all(spec[k] == v for k, v in world.spec.items())
    net = create(world)["Hybrid"].eval()
    assert tr.digest(tr.saved_state(net)) == spec["initial"]
    actor = SimulatorActor(world, front.Front())
    actor.net = net
    return actor


@torch.no_grad()
def load_actor(actor, name):
    ck = torch.load(W / "parents" / f"{name}.pt", weights_only=True, mmap=True, map_location="cpu")
    if name in ("1000", "2000"):
        study20.check_state(ck, read(F / "study2" / f"Hybrid-{name}" / "spec.json"), tr.digest)
        assert (
            ck["step"] == 40000
            and ck["sha"] == read(F / "study2" / f"Hybrid-{name}" / "complete.json")["sha"]
        )
        state = ck["model"]
    else:
        assert ck["step"] == 12 and ck["spec"] == read(W / "live" / name / "spec.json")
        with np.load(W / "live/training" / name / "round-00013.npz") as a:
            assert str(a["policy_sha"]) == ck["sha"]
        state = ck["master"]
    pars = actor.net.parameters_for_sft()
    assert list(state) == list(pars)
    for k, t in pars.items():
        t.copy_(state[k])
    assert tr.digest(tr.saved_state(actor.net)) == ck["sha"]
    print("loaded", name, ck["sha"][:12], flush=True)


def records(name, mode="first"):
    with open(W / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    source = "SFT" if name in ("1000", "2000") else "RL"
    rows = [
        r
        for r in rows
        if r["group"] == source
        and r["arm"] == name
        and r["reach"] == "True"
        and (source == "SFT" or int(r["rnd"]) == 13)
    ]
    cache = {}
    for r in rows:
        original = int(r["rnd"])
        if source == "RL":
            f = W / "live/training" / name / "round-00013.npz"
        else:
            f = (
                F
                / "reward_v1/raw"
                / ("audit" if original >= 21100000 else "fit")
                / name
                / f"{original}.npz"
            )
        if f not in cache:
            with np.load(f) as x:
                cache[f] = {
                    k: x[k] for k in ["rgb", "agent", "state", "action", "lengths", "seeds"]
                }
        x = cache[f]
        i = int(r["index"])
        n = int(x["lengths"][i])
        start = int(x["lengths"][:i].sum())
        rgb = x["rgb"][start + i : start + i + n + 1]
        pos = x["agent"][start + i : start + i + n + 1]
        s = x["state"][start + i : start + i + n + 1]
        a = x["action"][start : start + n]
        seed = int(r["scene"])
        assert x["seeds"][i] == seed and len(rgb) == n + 1
        if mode == "first":
            if not r["firstdec"]:
                continue
            t = int(float(r["firstdec"]))
            assert t % 8 == 0 and t < n and s[t, 8] >= 0.9
        elif mode == "mid":
            t = int(float(r["arrival"]))
            if t % 8 not in (1, 2, 3, 4):
                continue
            t = (t // 8) * 8 + 4
            if t >= n:
                continue
        else:
            raise ValueError(mode)
        yield SimpleNamespace(
            who=name,
            i=i,
            eid=int(r["episode"]),
            scene=seed,
            t=t,
            n=n,
            rgb=rgb[: t + 1],
            p=pos[: t + 1],
            s=s[: t + 1],
            a=a[:t],
            tail=a[t : t + 8],
            c=s[t, 8],
        )


def select(state, mask, other):
    return tree_map(
        lambda a, b: torch.where(mask.reshape(len(mask), *([1] * (a.ndim - 1))), a, b), state, other
    )


@torch.no_grad()
def warm(actor, items):
    length = np.array([i.t for i in items])
    assert min(length) >= 16
    n = len(items)
    rgbs = np.concatenate([i.rgb[:-1] for i in items])
    delta = np.concatenate([(i.a - i.p[:-1]).astype(np.float32) for i in items])
    z = torch.cat([actor.world.encode(actor.front(x))[1] for x in torch.from_numpy(rgbs).split(48)])
    ds = torch.as_tensor(delta, device="cuda")
    start = np.cumsum(np.r_[0, length[:-1]])
    prev = length[:, None] - 5 + np.arange(5)
    steps = torch.as_tensor((prev // 5).reshape(-1), device="cuda")
    ix = torch.as_tensor((start[:, None] + prev % 5).reshape(-1), device="cuda")
    state = None
    for j in range(int(prev.max() // 5)):
        mask = steps > j
        ii = torch.where(mask, ix + 5 * j, 0)
        _, new = actor.world.step(z[ii], state, ds[ii[:, None] + torch.arange(5, device="cuda")])
        state = select(new, mask, state) if j >= 2 else new
    state = tree_map(lambda x: x.reshape(n, 5, *x.shape[1:]).cpu().contiguous(), state)
    tail = torch.as_tensor(start[:, None] + prev, device="cuda")
    return {"state": state, "z": z[tail].cpu(), "d": ds[tail].cpu(), "ids": [i.eid for i in items]}


def encode_bank(actor, name, mode):
    items = list(records(name, mode))
    print("bank", name, mode, len(items), sum(x.t for x in items))
    for j in range(0, len(items), 16):
        out = W / "bank" / f"{mode}-{name}-{j}.pt"
        if out.exists():
            continue
        s = time.time()
        b = warm(actor, items[j : j + 16])
        torch.save(b, out.with_suffix(".tmp"))
        out.with_suffix(".tmp").replace(out)
        print(
            "saved",
            name,
            j,
            len(b["ids"]),
            round(time.time() - s, 1),
            "s",
            time.strftime("%T"),
            flush=True,
        )


if __name__ == "__main__":
    (W / "bank").mkdir(exist_ok=True)
    actor = actor_setup()
    for name in sys.argv[2:]:
        load_actor(actor, name)
        encode_bank(actor, name, sys.argv[1])
