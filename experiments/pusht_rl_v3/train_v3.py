"""Paired 20k SFT, fixed test, separate selection panel, direct Flow PPO."""

import copy, hashlib, math
import numpy as np
import torch
from torch import nn
from common import checkpoint, start, clock, spec, digest, save
from v3model import Policy, Taps, draws, demos, DATA, EXTRA, CACHE_SHA
from protocol import code, read, cases, TEST, SCREEN, ARMS, SEEDS, STEPS, ITERS, RUN
from learn import evaluate, Pool, DEV
from direct import UnitNoise, Value, collect, update, SIGMA


def identity(arm, seed):
    return dict(
        **spec(seed, ["features", "policy", "vision", "simulator", "learn", "common"]),
        code=code(),
        arm=arm,
        steps=STEPS,
        batch=64,
        features=CACHE_SHA,
        taps=digest(DATA / "taps.pt"),
    )


def dataset(device):
    x, y = demos(device)
    e = torch.load(DATA / "taps.pt", map_location=device, weights_only=True)
    assert e.shape == (len(x), EXTRA) and e.isfinite().all()
    return torch.cat((x, e), 1), y


def groups(actor):
    out = [dict(params=list(actor.flow.parameters()), lr=0.0003, scale=1.0)]
    if actor.tail is not None:
        out.append(
            dict(
                params=[p for p in actor.tail.parameters() if p.requires_grad],
                lr=0.00001,
                scale=1 / 30,
            )
        )
    return out


def fit_one(model, ema, opt, x, y, step, gen=None):
    lr = 0.0003 * min(1, step / 500) * (0.55 + 0.45 * math.cos(math.pi * step / STEPS))
    for group in opt.param_groups:
        group["lr"] = lr * group["scale"]
    ids = torch.randint(len(x), (64,), device=x.device, generator=gen)
    noise = draws(len(ids), x.device, gen)
    loss = model.regression(x[ids], y[ids], noise)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    if step == 1:
        if model.arm != "A":
            assert model.flow.gate.weight.grad.norm() > 0
        if model.tail is not None:
            for module in (model.tail.vit, model.tail.dyn):
                assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())
    opt.step()
    with torch.no_grad():
        pairs = [
            (q, p)
            for q, p in zip(ema.parameters(), model.parameters(), strict=True)
            if p.requires_grad
        ]
        torch._foreach_lerp_(
            [q for q, p in pairs], [p for q, p in pairs], max(0.003, 2 / (step + 1))
        )
    return torch.stack((loss.detach(), grad)), ids, torch.cat(noise, 1)


def tensor_hash(values):
    return hashlib.sha256(torch.stack(values).cpu().numpy().tobytes()).hexdigest()


def sft(out, core, cfg):
    torch.set_float32_matmul_precision("high")
    x, y = dataset(core.device)
    model = Policy(cfg["arm"], cfg["seed"], core).cuda()
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(groups(model), weight_decay=0.001, fused=True)
    initial = digest_params(model.flow)
    ck = start(out, "sft", model, opt, cfg)
    if ck:
        ema.load_state_dict(ck["ema"])
    else:
        torch.cuda.manual_seed(cfg["seed"])
    rows = ck.get("rows", [])
    first = ck.get("step", 0) + 1
    del ck
    start_time = clock()
    metrics, indices, noises = [], [], []
    for i in range(first, STEPS + 1):
        values, ids, noise = fit_one(model, ema, opt, x, y, i)
        metrics.append(values)
        indices.append(ids)
        noises.append(noise)
        if i in (1, 100) or i % 500 == 0:
            loss, grad = torch.stack(metrics).mean(0).tolist()
            elapsed = clock() - start_time
            assert math.isfinite(loss)
            row = dict(
                step=i,
                loss=loss,
                grad=grad,
                lr=opt.param_groups[0]["lr"],
                steps_s=len(metrics) / elapsed,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                ids=tensor_hash(indices),
                random=tensor_hash(noises),
                initial=initial,
            )
            rows.append(row)
            print("SFT", out, i, loss, grad, row["steps_s"], flush=True)
            checkpoint(out, "sft", i, model, opt, cfg, rows, ema=ema.state_dict())
            metrics, indices, noises = [], [], []
            start_time = clock()
    save(out / "sft-final.pt", dict(policy=ema.state_dict(), spec=cfg))
    torch.set_float32_matmul_precision("highest")


def digest_params(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_sft(out, core, cfg):
    result = Policy(cfg["arm"], cfg["seed"], core).to(core.device)
    ck = torch.load(out / "sft-final.pt", weights_only=True, map_location="cpu")
    assert ck["spec"] == cfg
    result.load_state_dict(ck["policy"])
    return result.eval()


def score(out, core, policy, panel, name):
    path = out / (name + ".json")
    if not path.exists():
        pool = Pool(4)
        try:
            evaluate(pool, core, policy, UnitNoise(), np.array(panel), path)
        finally:
            pool.close()
    return cases(path, list(panel))


def direct_train(out, core, cfg):
    seed = cfg["seed"]
    parent = digest(out / "sft-final.pt")
    assert read(out / "sft-done.json")["parent"] == parent
    assert cfg["arm"] in read(RUN / "selection.json")["selected"]
    actor = load_sft(out, core, cfg)
    if actor.tail is not None:
        actor.tail.requires_grad_(False)
    anchor = copy.deepcopy(actor).requires_grad_(False)
    torch.manual_seed(seed + 54321)
    net = nn.ModuleDict(dict(actor=actor, critic=Value().cuda()))
    opt = torch.optim.Adam(
        [
            dict(params=actor.flow.parameters(), lr=2e-6),
            dict(params=net["critic"].parameters(), lr=0.001),
        ],
        eps=1.0e-5,
    )
    cfg = dict(
        **cfg,
        parent=parent,
        selection=digest(RUN / "selection.json"),
        iters=ITERS,
        sigma=SIGMA,
        lr=2e-6,
        bc=0.1,
        kl=0.01,
        ppo_batch=32,
    )
    demo = dataset(core.device)
    ck = start(out, "rl", net, opt, cfg)
    rows = ck.get("rows", [])
    total = rows[-1]["total"] if rows else 0
    begin = ck.get("step", 0)
    del ck
    pool = Pool(4)
    try:
        if begin and begin % 16 == 0:
            evaluate(pool, core, actor, UnitNoise(), DEV, out / f"dev-{begin}.json")
        for j in range(begin + 1, ITERS + 1):
            tic = clock()
            seeds = 200000 + np.arange((j - 1) * 32, j * 32)
            assert not np.intersect1d(seeds, np.r_[SCREEN, TEST, DEV]).size
            summary, buf = collect(pool, core, actor, net["critic"], seeds, seed * 100000 + j)
            metrics = update(net, anchor, opt, buf, demo)
            total += summary["steps"]
            rows.append(
                dict(
                    iter=j,
                    total=total,
                    **summary,
                    **metrics,
                    seconds=clock() - tic,
                    peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                )
            )
            if j == 1:
                assert digest_params(actor.flow) != digest_params(anchor.flow)
            if j == 1 or j % 4 == 0:
                checkpoint(out, "rl", j, net, opt, cfg, rows)
                print("PPO", out, j, rows[-1], flush=True)
            if j % 16 == 0:
                evaluate(pool, core, actor, UnitNoise(), DEV, out / f"dev-{j}.json")
    finally:
        pool.close()
    assert digest(out / "sft-final.pt") == parent
    save(out / "rl-final.pt", dict(policy=actor.state_dict(), spec=cfg))
    hits = score(out, core, actor, TEST, "test-rl")
    save(
        out / "rl-done.json",
        dict(parent=parent, hits=hits, iters=ITERS, total=total, final=digest(out / "rl-final.pt")),
        False,
    )


def train(stage, arm, seed):
    assert arm in ARMS and seed in SEEDS and stage in ("sft", "rl")
    out = RUN / arm / str(seed)
    out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    core = Taps("cuda")
    cfg = identity(arm, seed)
    if stage == "rl":
        return direct_train(out, core, cfg)
    if not (out / "sft-final.pt").exists():
        sft(out, core, cfg)
    policy = load_sft(out, core, cfg)
    assert read(out / "sft.json")["step"] == STEPS
    screen = score(out, core, policy, SCREEN, "screen")
    hits = score(out, core, policy, TEST, "test-sft")
    save(
        out / "sft-done.json",
        dict(screen=screen, hits=hits, parent=digest(out / "sft-final.pt"), steps=STEPS),
        False,
    )
