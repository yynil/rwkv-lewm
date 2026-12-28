"""Real closed-loop and gradient checks. These seeds are outside every evaluation panel."""

import copy, os, tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from learn import Pool, rollout, DEV
from direct import UnitNoise, collect, update, Value
from protocol import put, code, SEEDS, ARMS, TEST, SCREEN, select, sha
from train_v3 import fit_one, groups, digest_params, dataset
from v3model import Policy, Taps, demos, build_cache, DATA
from common import save, checkpoint, start
from direct import logp
from v3model import draws


def pairing_test():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for a in ARMS:
            for seed in SEEDS:
                d = root / a / str(seed)
                d.mkdir(parents=True)
                k = ord(a) - 64
                put(
                    d / "screen.json",
                    dict(
                        summary=dict(hits=k, n=100),
                        rows=[
                            dict(seed=s, success=i < k, steps=1, coverage=float(i < k))
                            for i, s in enumerate(SCREEN)
                        ],
                    ),
                )
        assert select(root)["selected"] == ["F", "E"]
        assert not set(SCREEN) & (set(TEST) | set(DEV))


def smoke(device):
    torch.set_num_threads(1)
    pairing_test()
    assert (
        sha(DATA / "train.npz")
        == "06b72ca9e13e4110f35ff923b60032d071fc3f5d8900f75d064426f60f687623"
    )
    assert (
        sha(DATA / "rgb.bin") == "86f61bbf68bfd45848a8556535f00a2e891a5922281e08915b4291a362f7ed54"
    )
    core = Taps(device)
    x, y = demos(device)
    seeds = np.arange(530000, 530004)
    pool = Pool(2)
    try:
        unit = UnitNoise()
        baseline = Policy("A", 1000, core).to(device)
        torch.manual_seed(777)
        original = baseline.flow.loss(x[:64], y[:64])
        torch.manual_seed(777)
        torch.testing.assert_close(
            original, baseline.regression(x[:64], y[:64], draws(64, device)), rtol=0, atol=0
        )
        first, buf, _ = rollout(pool, core, baseline, unit, seeds, 871, False, 16)
        second, buf2, _ = rollout(pool, core, baseline, unit, seeds, 871, False, 16)
        assert first == second
        for l, r in zip(buf, buf2, strict=True):
            torch.testing.assert_close(l, r)
        sample = buf[0]
        assert not sample[:4, -1].any() and sample[4:, -1].all()
        assert sample[:4, 224:416].abs().max() == 0
        n = torch.randn(len(sample), 16, device=device)
        pos = torch.ones(len(sample), 2, device=device) * 256
        torch.testing.assert_close(
            baseline.flow.sample(sample[:, :416], n, pos), baseline.sample(sample, n, pos)
        )
        y = y[: len(sample)]
        initial = {}
        res = {}
        first_draw = None
        for arm in ARMS:
            p = Policy(arm, 1000, core).to(device)
            initial[arm] = digest_params(p.flow)
            torch.testing.assert_close(p.inputs(sample), sample[:, :416], atol=0, rtol=0)
            ema = copy.deepcopy(p).requires_grad_(False)
            opt = torch.optim.AdamW(groups(p), weight_decay=0.001, fused=device == "cuda")
            gen = torch.Generator(device=device).manual_seed(999)
            val, ids, noises = fit_one(p, ema, opt, sample, y, 1, gen)
            if first_draw is None:
                first_draw = (ids, noises)
            else:
                assert all(torch.equal(l, r) for l, r in zip((ids, noises), first_draw))
            assert initial[arm] != digest_params(p.flow)
            res[arm] = dict(
                parameters=sum(q.numel() for q in p.parameters() if q.requires_grad),
                loss=val[0].item(),
            )
            print("step", arm, res[arm])
            if arm == "B":
                with tempfile.TemporaryDirectory(dir="logs") as td:
                    dst = Path(td)
                    if device == "cuda":
                        checkpoint(dst, "sft", 1, p, opt, {}, [], ema=ema.state_dict())

                        def run():
                            ck = start(dst, "sft", p, opt, {})
                            ema.load_state_dict(ck["ema"])
                            fit_one(p, ema, opt, sample, y, 2)
                            return digest_params(p), digest_params(ema)

                        assert run() == run()
                    else:
                        save(dst / "test.pt", dict(policy=ema.state_dict()))
                        p.load_state_dict(torch.load(dst / "test.pt", weights_only=True)["policy"])
                        assert digest_params(p) == digest_params(ema)
            del p, opt, ema
        assert initial["C"] == initial["E"] and initial["D"] == initial["F"]
        assert res["C"] == dict(parameters=res["C"]["parameters"], loss=res["E"]["loss"])
        assert res["D"]["loss"] == res["F"]["loss"]
        baseline = Policy("E", 1000, core).to(device)
        baseline.tail.requires_grad_(False)
        anchor = copy.deepcopy(baseline).requires_grad_(False)
        net = nn.ModuleDict(dict(actor=baseline, critic=Value().to(device)))
        opt = torch.optim.Adam(
            [
                dict(params=baseline.flow.parameters(), lr=2e-6),
                dict(params=net["critic"].parameters(), lr=0.001),
            ],
            eps=1e-5,
        )
        _, data = collect(pool, core, baseline, net["critic"], seeds, 4521, horizon=24)
        obs, noise, actions, old, _, adv = data
        ratio = (logp(actions, baseline.predict(obs, noise)) - old).exp()
        grad = torch.autograd.grad(
            -(ratio * (adv - adv.mean())).mean(), baseline.flow.net[-1].weight
        )[0]
        assert grad.isfinite().all() and grad.norm() > 0
        out = update(net, anchor, opt, data, (sample, y), rounds=1)
        assert digest_params(baseline.flow) != digest_params(anchor.flow)
        assert digest_params(baseline.tail) == digest_params(anchor.tail)
        assert all(q.grad is None for q in core.m.parameters())
        print("direct actor change, frozen history and finite loss", out)
    finally:
        pool.close()
    if device == "cuda":
        build_cache(core)
        full, _ = dataset(device)
        assert full.shape[0] == 25650
        print("cache verified")
    return res


def verify(device):
    assert __debug__
    if device == "cpu":
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    params = smoke(device)
    proof = dict(code=code(), rows=params)
    if device == "cuda":
        proof["taps"] = sha(DATA / "taps.pt")
    put(Path("logs") / (device + ".json"), proof)
    print(device, "acceptance passed")


if __name__ == "__main__":
    verify("cpu")
