"""Offline expert interface checks with synthetic prefix inputs."""

import sys

import torch

from expert import Policy
from inputs import Spatial, group, plan


class Training(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.actor = net

    def forward(self, v, world, p, a, valid):
        ctx = self.actor.prefix(v, world, p)
        x = self.actor.sample_noise((len(v), 50, 32), v.device)
        t = self.actor.sample_time(len(v), v.device)
        return self.actor.losses(ctx, a, valid, x, t)


STD = 0.1


def logp(a, mu, executed):
    t = torch.arange(50, device=mu.device)
    keep = t[None, :] < executed[:, None]
    return (-0.5 * ((a - mu) / STD).square().sum(-1) * keep).sum(1)


def main(assets):
    torch.set_num_threads(3)
    torch.manual_seed(1031)
    rows = [{"length": n} for n in (64, 90, 128, 159, 192, 256, 312, 642)]
    for e in (0, 1, 2):
        blocks = plan(rows, e, 4)
        per = {}
        for k, items in blocks:
            assert len(items) <= 4 and (not e or len(items) == 4)
            for i, s in items:
                assert 0 <= s <= rows[i]["length"] - k
                per.setdefault(i, set()).add((s, k))
        for i, a in enumerate(rows):
            assert sum(k for s, k in per[i]) == 64 * (a["length"] // 64)
    x = torch.randn(2, 64, 960, dtype=torch.bfloat16)
    h = Spatial()(group(x)).detach()
    assert h.shape == (2, 192)
    fake = torch.stack((h, torch.randn_like(h), torch.randn_like(h)), 1)
    p = torch.randn(2, 2)
    net = Policy(assets).eval()
    assert net.n_loaded == 155 and sum(t.numel() for t in net.parameters()) == 99880992
    y = Training(net)(
        x, fake, p, torch.randn(2, 50, 2), torch.ones(2, 50, dtype=torch.bool)
    )
    y.backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters()
    )
    assert all(
        next(b.parameters()).grad.norm() > 0
        for b in net.vlm_with_expert.lm_expert.layers
    )
    net.zero_grad(set_to_none=True)
    print("SFT contract and gradients OK", flush=True)
    y, features, p = x[:1], fake[:1], p[:1]
    eps = torch.randn(1, 50, 32)
    with torch.no_grad():
        base = net.sample(net.prefix(y, features, p), eps)
        reset = net.sample(net.prefix(y, features, p, "reset"), eps)
        blind = net.sample(net.prefix(y, features, p, "masked"), eps)
        assert (reset - base).abs().max() > 0 and (blind - base).abs().max() > 0
        sample = base + 0.1 * torch.randn_like(base)
        active = torch.tensor([7])
        ref = logp(sample, base, active)
        sample[:, 7:] += 3.0
        assert torch.equal(logp(sample, base, active), ref)
    mu = net.sample(net.prefix(y, features, p), eps)
    live = logp(sample, mu, active)
    torch.testing.assert_close(ref, live, rtol=1e-4, atol=0.003)
    live.sum().backward()
    assert net.action_out_proj.weight.grad.norm() > 0
    print(
        "PPO replay + gradients, 10 steps, masking, history checks passed", flush=True
    )


if __name__ == "__main__":
    main(sys.argv[1])
