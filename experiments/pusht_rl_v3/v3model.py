"""Six paired policies. E/F adapt only readouts that cannot change the cached history."""

import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import G, DIM, K, SCALE, DATA, Backbone
from policy import Flow
from protocol import ARMS
from common import digest, save

CACHE_SHA = "dc3f48e1fb3bce444d6218c4b301e8e8af4f9db0d30ecebc435e1b05f13f35c0"
SIZES = dict(B=(256, 192, 384, 512, 3), C=(256, 192, 768, 1024, 5), D=(384, 384, 1024, 2048, 6))
EXTRA = 192 * 4 + 1


class Taps(Backbone):
    def __init__(self, device):
        super().__init__(device)
        last = self.m.dynamics.layers[-1]

        def capture(name):
            def tap(mod, args):
                setattr(self, name, args[0][:, 0].detach().float().clone())

            return tap

        self.m.encoder.encoder.layer[-1].layernorm_after.register_forward_pre_hook(
            capture("visual")
        )
        last.norm2.register_forward_pre_hook(capture("residual"))
        last.mlp.register_forward_pre_hook(capture("conditioned"))
        last.adaLN_modulation.register_forward_hook(self.gate_hook)

    def gate_hook(self, mod, args, out):
        self.multiplier = out[:, 0, -192:].detach().float().clone()

    def history(self, n, ref):
        if self.mem is None:
            return ref.new_zeros((n, 577))
        return torch.cat((self.residual, self.conditioned, self.multiplier, ref.new_ones(n, 1)), 1)

    def combine(self, geo, z, mem):
        return torch.cat((super().combine(geo, z, mem), self.visual, self.history(len(z), z)), 1)


class Tail(nn.Module):
    def __init__(self, m):
        super().__init__()
        v = m.encoder.encoder.layer[-1]
        self.vit = copy.deepcopy(nn.Sequential(v.layernorm_after, v.intermediate, v.output.dense))
        self.ln = copy.deepcopy(m.encoder.layernorm)
        self.proj = copy.deepcopy(m.projector)
        self.dyn = copy.deepcopy(m.dynamics.layers[-1].mlp)
        self.norm = copy.deepcopy(m.dynamics.norm)
        # Hooks belong to the frozen feature extractor only.
        for sub in self.modules():
            sub._forward_pre_hooks.clear()
            sub._forward_hooks.clear()
        self.requires_grad_(True)
        self.proj.requires_grad_(False)
        self.eval()

    def forward(self, extra):
        v, x, c, g, valid = extra.split([192, 192, 192, 192, 1], dim=1)
        z = self.proj(self.ln(v + self.vit(v)))
        mem = self.norm(x + g * self.dyn(c)) * valid
        return torch.cat((F.layer_norm(z, (192,)), mem), 1)


class Block(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, h), nn.SiLU(), nn.Linear(h, w))

    def forward(self, x):
        return x + self.net(x)


class Gated(Flow):
    def __init__(self, arm):
        nn.Module.__init__(self)
        a, b, w, h, l = SIZES[dict(E="C", F="D").get(arm, arm)]
        self.hidden = nn.Sequential(nn.Linear(384, a), nn.SiLU(), nn.Linear(a, b), nn.LayerNorm(b))
        self.gate = nn.Linear(DIM, 3)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.net = nn.Sequential(
            nn.Linear(G + b + 2 * K + 17, w),
            *[Block(w, h) for _ in range(l)],
            nn.LayerNorm(w),
            nn.Linear(w, 2 * K),
        )
        self.register_buffer("freq", torch.arange(1, 9) * torch.pi)
        self.register_buffer("scale", SCALE[None, :, None].clone())

    def context(self, x):
        parts = x.split([G, 192, 192], 1)
        norm = torch.cat([F.layer_norm(q, (q.shape[1],)) for q in parts], 1)
        gates = (2 * self.gate(norm).sigmoid()).unbind(1)
        geo, z, mem = [q * g[:, None] for q, g in zip(parts, gates, strict=True)]
        return torch.cat((geo, self.hidden(torch.cat((z, mem), 1))), 1)


class Policy(nn.Module):
    def __init__(self, arm, seed, core):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        torch.manual_seed(seed)
        self.flow = Flow() if arm == "A" else Gated(arm)
        self.tail = None
        if arm in "EF":
            self.tail = Tail(core.m)
            self.origin = copy.deepcopy(self.tail).requires_grad_(False)
        # No batch updates or dropout in the readout, even during optimization.
        self.eval()

    def inputs(self, x):
        if self.tail is None:
            return x[:, :DIM].contiguous()
        extra = x[:, DIM:]
        delta = self.tail(extra) - self.origin(extra)
        return torch.cat([x[:, :G], x[:, G:DIM] + delta], 1)

    def context(self, x):
        return self.flow.context(self.inputs(x))

    def regression(self, x, y, random):
        t, a, jitter = random
        q = self.inputs(x)
        q = torch.cat((q[:, :G] + jitter * 0.013, q[:, G:]), 1)
        return (
            (self.flow.velocity(self.flow.context(q), torch.lerp(a, y, t), t) - (y - a))
            .square()
            .mean()
        )

    def predict(self, x, noise):
        ctx = self.context(x)
        out = noise
        for j in range(10):
            out = out + 0.1 * self.flow.velocity(ctx, out, out.new_full((len(out), 1), j * 0.1))
        return out

    def actions(self, out, pos):
        return (pos[:, None] + out.view(-1, K, 2) * self.flow.scale).clamp(0, 512)

    def sample(self, x, noise, pos):
        return self.actions(self.predict(x, noise), pos)


def draws(n, device, generator=None):
    opt = dict(device=device, generator=generator)
    return torch.rand(n, 1, **opt), torch.randn(n, 2 * K, **opt), torch.randn(n, G, **opt)


def demos(device):
    assert digest(DATA / "features.pt") == CACHE_SHA
    x, y = torch.load(DATA / "features.pt", weights_only=True, map_location=device)
    assert x.shape == (25650, DIM) and y.shape == (len(x), 16)
    assert x.isfinite().all() and y.isfinite().all()
    return x, y


@torch.no_grad()
def build_cache(core):
    # V2 front end, identical ordering. Save the inputs of the unfrozen submodules.
    x, y = demos(core.device)
    d = np.load(DATA / "train.npz")
    ep, step = d["ep"], d["frame"]
    assert len(ep) == len(x) and len(set(ep)) == 206
    rgb = np.memmap(DATA / "rgb.bin", np.uint8, mode="c", shape=(len(x), 96, 96, 3))
    z, visual = [], []
    for im in torch.from_numpy(rgb).split(128):
        z.append(core.encode(im))
        visual.append(core.visual)
    z = torch.cat(z)
    torch.testing.assert_close(F.layer_norm(z, (192,)), x[:, G : G + 192], atol=0, rtol=0)
    p, a = [torch.tensor(d[k], device=core.device) for k in ("pos", "act")]
    ends = np.flatnonzero(np.r_[np.diff(ep) != 0, True])
    starts = np.flatnonzero(step < K)
    last = ends[ep[starts]]
    core.mem = None
    mem = torch.zeros_like(z)
    hist = z.new_zeros(len(x), 577)
    for t in range(0, int(step.max()), K):
        valid = starts + t + K <= last
        if not valid.any():
            break
        j = np.where(valid, starts + t, 0)
        seq = j[:, None] + np.arange(K)
        out = core.transition(z[j], a[seq] - p[seq])
        dest = j[valid] + K
        assert np.all(ep[dest] == ep[j[valid]])
        mem[dest] = out[valid]
        hist[dest] = core.history(len(z[j]), z)[valid]
    core.mem = None
    torch.testing.assert_close(mem, x[:, G + 192 :], rtol=0, atol=0)
    assert np.array_equal(hist[:, -1].cpu().numpy(), step >= K)
    extra = torch.cat([torch.cat(visual), hist], 1)
    assert extra.shape == (len(x), EXTRA) and extra.isfinite().all()
    save(DATA / "taps.pt", extra.cpu())
