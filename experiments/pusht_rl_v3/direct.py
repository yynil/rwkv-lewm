"""PPO over action chunks conditional on independent Flow noise. PPO updates Flow itself."""

import torch
from torch import nn
import numpy as np
from features import geometry, K, DIM
from learn import stats
from v3model import draws

SIGMA = 0.10


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM, 512), nn.Tanh(), nn.Linear(512, 256), nn.Tanh(), nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x[:, :DIM]).squeeze(-1)


class UnitNoise(nn.Module):
    def forward(self, x):
        mean = x.new_zeros(len(x), 2 * K)
        return torch.distributions.Normal(mean, torch.ones_like(mean)), mean[:, 0]


def logp(target, mean):
    # The fixed Gaussian normalization cancels from the likelihood ratio.
    return -0.5 * ((target - mean) / SIGMA).square().sum(-1)


@torch.no_grad()
def collect(pool, core, actor, critic, seeds, rng, horizon=300):
    n = len(seeds)
    device = core.device
    gen = torch.Generator(device=device).manual_seed(rng)
    obs, _ = pool.call("reset", seeds, False)
    best = np.zeros(n)
    last = np.zeros(n)
    total = np.zeros(n, dtype=int)
    hits = np.zeros(n, dtype=bool)
    alive = np.ones_like(hits)
    core.mem = None
    mem = torch.zeros(n, 192, device=device)
    prev = None
    records = []
    for t in range(0, horizon, K):
        ims, p, b, p0, b0, _, _ = obs
        p, b, p0, b0 = [
            torch.as_tensor(q, dtype=torch.float32, device=device) for q in (p, b, p0, b0)
        ]
        geo = geometry(p, b, p0, b0, p if prev is None else prev)
        z = core.encode(torch.from_numpy(ims))
        x = core.combine(geo, z, mem)
        noise = torch.randn(n, 2 * K, generator=gen, device=device)
        mean = actor.predict(x, noise)
        sample = mean + SIGMA * torch.randn(n, 2 * K, generator=gen, device=device)
        acts = actor.actions(sample, p)
        assert torch.isfinite(sample).all()
        obs, _ = pool.call("step", acts.cpu().numpy(), False)
        prev = acts[:, -1]
        mem = core.transition(z, torch.as_tensor(obs[5], device=device))
        steps, hit, peak, cov, done = obs[6].T
        assert np.array_equal(steps > 0, alive)
        if t == 0:
            last = cov.copy()
        reward = 2 * (cov - last) + np.maximum(peak - best, 0) + 3 * hit - 0.003 * steps
        records.append(
            (
                x,
                noise,
                sample,
                logp(sample, mean),
                critic(x),
                *[
                    torch.as_tensor(q, dtype=torch.float32, device=device)
                    for q in (reward, alive.copy(), 1.0 - done)
                ],
            )
        )
        total += steps.astype(int)
        best = np.maximum(best, peak)
        hits |= hit.astype(bool)
        last = cov
        alive = ~done.astype(bool)
        if not alive.any():
            break
    if horizon == 300:
        assert not alive.any() and np.all(hits | (total == 300))
    rows = [
        dict(seed=int(s), success=bool(ok), steps=int(l), coverage=float(c))
        for s, ok, l, c in zip(seeds, hits, total, best)
    ]
    x, noise, a, old, val, r, mask, go = [torch.stack(q) for q in zip(*records)]
    adv = torch.zeros_like(r)
    nv = ga = 0.0
    for t in reversed(range(len(r))):
        ga = (r[t] + 0.99 * go[t] * nv - val[t] + 0.99 * 0.95 * go[t] * ga) * mask[t]
        adv[t] = ga
        nv = val[t]
    return stats(rows), tuple(q[mask.bool()] for q in (x, noise, a, old, val + adv, adv))


def update(net, anchor, opt, data, demo, rounds=4):
    x, noise, a, old, ret, adv = data
    actor, critic = net["actor"], net["critic"]
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.0e-6)
    with torch.no_grad():
        check = logp(a, actor.predict(x, noise))
        # Different rows per matmul at collection and update. Keep TF32 off here.
        torch.testing.assert_close(check, old, atol=0.003, rtol=0.0001)
        prior = anchor.predict(x, noise)
    metrics = []
    dx, dy = demo
    for _ in range(rounds):
        for i in torch.randperm(len(x), device=x.device).split(256):
            mu = actor.predict(x[i], noise[i])
            ratio = (logp(a[i], mu) - old[i]).exp()
            policy = -torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()
            value = (critic(x[i]) - ret[i]).square().mean()
            kl = 0.5 * ((mu - prior[i]) / SIGMA).square().sum(-1).mean()
            ids = torch.randint(len(dx), (64,), device=x.device)
            bc = actor.regression(dx[ids], dy[ids], draws(len(ids), x.device))
            loss = policy + 0.5 * value + 0.01 * kl + 0.1 * bc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(actor.flow.parameters(), 1.0, error_if_nonfinite=True)
            vg = nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            metrics.append(
                torch.stack(
                    [
                        policy.detach(),
                        value.detach(),
                        bc.detach(),
                        kl.detach(),
                        grad,
                        vg,
                        ((ratio.detach() - 1).abs() > 0.2).float().mean(),
                    ]
                )
            )
    vals = torch.stack(metrics).mean(0)
    assert vals.isfinite().all()
    return dict(
        zip(
            ["policy_loss", "value_loss", "bc", "kl_sft", "actor_grad", "critic_grad", "clip"],
            vals.tolist(),
        )
    )
