"""Paired on-policy PushT updates for the frozen Hybrid prefix and native flow expert."""

import math
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 32
GROUP = 4
CHUNK = 50
EXEC = 8
HORIZON = 300
CALLS = math.ceil(HORIZON / EXEC)
DRAWS = 4
SIGMA = 0.05
LR = 5e-7
CRITIC_LR = 1e-4
CLIP = 0.2
PASSES = 2
ITERS = 96
EVALUATIONS = (24, 48, 72, 96)
SAVE = (1, *range(12, ITERS + 1, 12))
FIRST = 8_000_000
SUCCESS_METHODS = ("D", "Drep")
D_JOBS = tuple((m, seed) for seed in (1000, 2000) for m in SUCCESS_METHODS)
GAE_LAMBDA = 0.95


def starts(seed, j):
    assert seed in (1000, 2000) and 1 <= j <= ITERS
    base = FIRST + seed * 1000 + (j - 1) * (BATCH // GROUP)
    return [base + i // GROUP for i in range(BATCH)]


def draws(seed, j, device, *, repeat=False):
    # Pre-draw every time slot, independent of episode termination or update order.
    gen = torch.Generator(device=device).manual_seed(53_000_000 + seed * 1000 + j)
    eps = torch.randn((CALLS, BATCH, CHUNK, 32), generator=gen, device=device)
    if repeat:
        # Keep all flow noise and starting scenes fixed. Only action jitter is redrawn.
        gen.manual_seed(71_000_000 + seed * 1000 + j)
    eta = torch.randn((CALLS, BATCH, EXEC, 2), generator=gen, device=device)
    return eps, eta


def objective(dlog, adv, mask):
    ratio = dlog.clamp(-20.0, 20.0).exp()
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP) * adv
    active = mask.float()
    loss = -(torch.minimum(unclipped, clipped) * active).sum()
    stats = torch.stack(
        [
            (active * x).sum()
            for x in (
                ratio.detach(),
                (ratio.detach() - 1).abs().gt(CLIP).float(),
                dlog.detach().abs(),
                (ratio.detach() - 1 - dlog.detach()),
            )
        ]
    )
    return loss, stats


def logp(action, mu, count):
    # Conditional Gaussian on the executed prefix given the sampled initial flow noise.
    keep = torch.arange(EXEC, device=mu.device)[None] < count[:, None]
    return (-0.5 * ((action - mu[:, :EXEC]) / SIGMA).square().sum(-1) * keep).sum(1)


def rewards(peak, previous, success, taken):
    # Telescopes to success + 0.25 * peak overlap - 0.05 * fraction of horizon.
    return success.float() + 0.25 * (peak - previous) - 0.05 * taken.float() / HORIZON


def success_rewards(hit, count):
    """Pay one terminal point exactly once. No partial credit or timeout bonus."""
    active = count > 0
    assert hit.shape == active.shape and active[0].all()
    assert not (active[1:] & ~active[:-1]).any()
    assert ((hit == 0) | (hit == 1)).all() and not hit[~active].any()
    assert not (hit[:-1].bool() & active[1:]).any()
    assert (hit.sum(0) <= 1).all()
    return hit.float()


def remaining_budget(count):
    # Measured before the current decision. Never expose the time of a future success.
    return (1 - (count.cumsum(0) - count).float() / HORIZON).unsqueeze(-1)


@torch.no_grad()
def calibration(values, reward, active):
    """Out-of-update diagnostic. Compare stale values against observed binary outcomes."""
    target = reward.sum(0).expand_as(values)[active].float()
    raw = values[active].float()
    pred = raw.clamp(0, 1)
    ix = (10 * pred).long().clamp_max(9)
    bins = torch.stack(
        [
            torch.bincount(ix, weights=w, minlength=10)
            for w in (torch.ones_like(pred), pred, target)
        ],
        1,
    )
    return dict(
        brier=float((pred - target).square().mean()),
        raw_mse=float((raw - target).square().mean()),
        outside=float((pred != raw).float().mean()),
        prediction=float(pred.mean()),
        outcome=float(target.mean()),
        bins=bins.tolist(),
    )


def grouped(scores):
    x = scores.reshape(-1, GROUP)
    centered = x - x.mean(1, keepdim=True)
    std = x.std(1, keepdim=True, correction=0)
    # Zero spread means zero signal. Bound the weight of tiny differences.
    return (centered / std.clamp_min(0.05)).flatten(), (std < 1e-6).float().mean()


def gae(r, values, active):
    # Undiscounted finite horizon. Inactive padded decisions never bootstrap.
    adv = torch.zeros_like(r)
    tail = torch.zeros_like(r[0])
    nxt = torch.zeros_like(r[0])
    for t in reversed(range(len(r))):
        tail = (r[t] + nxt - values[t] + GAE_LAMBDA * tail) * active[t]
        adv[t] = tail
        nxt = values[t] * active[t]
    selected = adv[active]
    norm = (adv - selected.mean()) / selected.std(correction=0).clamp_min(1e-5)
    return norm * active, adv + values


def prefix_target(a, count):
    idx = torch.arange(CHUNK, device=a.device).expand(len(a), -1)
    valid = idx < count[:, None]
    # SFT-style endpoint padding. No target depends on a discarded command.
    last = (count - 1).clamp_min(0)
    actions = a.gather(1, idx.minimum(last[:, None]).unsqueeze(-1).expand(-1, -1, 2))
    return F.pad(actions, (0, 30)), valid


def flow_score(net, v, w, p, action, count, noise, times):
    # Negative half squared CFM error per executed action chunk, averaged over draws.
    a, valid = prefix_target(action, count)
    n = len(v)

    def repeat(x):
        return x.repeat_interleave(DRAWS, dim=0)

    inputs = net.inputs(repeat(v), repeat(w), repeat(p))
    raw = net.flow.forward(*inputs, repeat(a), noise=noise.flatten(0, 1), time=times.flatten())
    err = raw[:, :, :2].reshape(n, DRAWS, CHUNK, 2).sum(-1)
    return -0.5 * (err * valid[:, None]).sum(-1).mean(1)


def probes(seed, j, clock, device):
    g = torch.Generator(device=device).manual_seed(100_000_000 + seed * 10000 + j * CALLS + clock)
    noise = torch.randn((BATCH, DRAWS, CHUNK, 32), device=device, generator=g)
    t = (
        torch.arange(DRAWS, device=device)[None]
        + torch.rand((BATCH, DRAWS), device=device, generator=g)
    ) / DRAWS
    return noise, t.clamp(0.001, 0.999)


class Value(nn.Module):
    """Only frozen visual features, causal world taps and current agent position."""

    def __init__(self, *, clock=False):
        super().__init__()
        self.clock = clock
        d = 960 + 192 * 2 + 2 + int(clock)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.Tanh(), nn.Linear(256, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, v, w, p, budget=None):
        assert self.clock == (budget is not None)
        state = [v.float().mean(-2), w.float().mean(-2), w[..., -1, :], p.float()]
        if self.clock:
            state.append(budget)
        x = torch.cat(state, -1).detach()
        return self.head(x).squeeze(-1)


class Learner:
    """Native BF16/FP32 forward with FP32 master weights and AdamW moments."""

    def __init__(self, actor, method, seed):
        assert method in ("PPO", "FPO", *SUCCESS_METHODS)
        self.actor = actor
        self.net = actor.net.eval()
        self.params = self.net.parameters_for_sft()
        self.master = {
            k: nn.Parameter(p.detach().to(torch.float32, copy=True)) for k, p in self.params.items()
        }
        assert len(self.params) == 155 and sum(x.numel() for x in self.params.values()) == 99880992
        self.method, self.seed = method, seed
        self.flow_ratio = method != "PPO"
        self.success_only = method in SUCCESS_METHODS
        self.value = None
        if method != "FPO":
            self.value = Value(clock=self.success_only).to(actor.pm.device)
        groups = [dict(params=list(self.master.values()), lr=LR)]
        if self.value is not None:
            groups.append(dict(params=list(self.value.parameters()), lr=CRITIC_LR))
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=1e-10, fused=True)

    @torch.no_grad()
    def sync(self):
        for k, t in self.master.items():
            self.params[k].copy_(t)

    def optimize(self):
        assert all(
            p.grad is None
            for m in (self.actor.front, self.actor.world.m, self.net.flow.vlm_with_expert.vlm)
            for p in m.parameters()
        )
        for k, p in self.params.items():
            assert p.grad is not None
            self.master[k].grad = p.grad.detach().float()
            p.grad = None
        grad = nn.utils.clip_grad_norm_(list(self.master.values()), 1.0, error_if_nonfinite=True)
        if self.value is not None:
            self.value_grad = nn.utils.clip_grad_norm_(
                self.value.parameters(), 1.0, error_if_nonfinite=True
            )
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.sync()
        return grad

    def train(self, batch, j, stop):
        self.net.eval()
        v, w, p, eps, action, count, reward, old_mu = (
            batch[k] for k in ("v", "w", "p", "eps", "act", "count", "reward", "mu")
        )
        active = count > 0
        n = active.float().sum()
        rows = []
        value_inputs = (v, w, p)
        if self.success_only:
            success_rewards(reward, count)
            value_inputs += (remaining_budget(count),)
        with torch.no_grad():
            if self.value is not None:
                old_values = self.value(*value_inputs)
                adv, target = gae(reward, old_values, active)
                if self.success_only:
                    quality = calibration(old_values, reward, active)
            else:
                group, zero = grouped(reward.sum(0))
                adv = group[None] * active / active.sum(0).clamp_min(1)[None] * (n / BATCH)
            if not self.flow_ratio:
                old = [logp(a, m, k) for a, m, k in zip(action, old_mu, count, strict=True)]
            else:
                old = []
                for t in range(len(v)):
                    stop()
                    old.append(
                        flow_score(
                            self.net,
                            v[t],
                            w[t],
                            p[t],
                            action[t],
                            count[t],
                            *probes(self.seed, j, t, v.device),
                        )
                    )
        assert torch.isfinite(adv).all() and torch.isfinite(torch.stack(old)).all()
        for epoch in range(PASSES):
            stop()
            self.opt.zero_grad(set_to_none=True)
            self.net.zero_grad(set_to_none=True)
            totals = torch.zeros(6, device=v.device)
            replay = torch.zeros((), device=v.device)
            for t in range(len(v)):
                if t % 8 == 0:
                    stop()
                args = v[t], w[t], p[t]
                vf = torch.zeros((), device=v.device)
                if self.value is not None:
                    pred = self.value(*(x[t] for x in value_inputs))
                    vf = ((pred - target[t]).square() * active[t]).sum()
                if self.flow_ratio:
                    live = flow_score(
                        self.net, *args, action[t], count[t], *probes(self.seed, j, t, v.device)
                    )
                else:
                    mu = self.net.plan(*args, eps[t])
                    live = logp(action[t], mu, count[t])
                d = live - old[t]
                replay = torch.maximum(replay, d.detach().abs().max())
                loss, s = objective(d, adv[t], active[t])
                ((loss + 0.5 * vf) / n).backward()
                totals += torch.cat((s, torch.stack((loss.detach(), vf.detach()))))
                del live, loss, vf, d
            assert torch.isfinite(totals).all() and torch.isfinite(replay)
            if epoch == 0:
                assert replay.item() < 1e-4, (
                    f"behavior score changed before first update: {replay.item()}"
                )
            grad = self.optimize()
            rows.append(
                dict(
                    zip(
                        ("ratio", "clip", "abs_log_ratio", "ratio_gap", "policy_loss", "value_mse"),
                        (totals / n).tolist(),
                        strict=True,
                    ),
                    max_abs_log=float(replay),
                    grad=float(grad),
                )
            )
            if self.success_only:
                rows[-1]["critic_grad"] = float(self.value_grad)
        data = dict(active=int(n), epochs=rows)
        if self.value is None:
            data["flat_group_fraction"] = float(zero)
        if self.success_only:
            data["critic"] = quality
        return data
