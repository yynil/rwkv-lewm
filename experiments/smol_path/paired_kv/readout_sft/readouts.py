"""Four information paths into the same SmolVLA action expert."""

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("A", "B", "C", "D")
WIDTH = 192
PARAMETERS = 99_880_992 + WIDTH**2
ADAPTER = "vlm_with_expert.readout.delta"


def pack(arm, taps, h=None, z=None):
    if arm in ("A", "D"):
        assert taps.shape[1:] == (16, WIDTH)
        return taps
    assert arm in ("B", "C") and h.ndim == 2 and h.shape[1] == WIDTH
    if arm == "B":
        return h[:, None].expand(-1, 16, -1)
    assert z.shape == h.shape
    return torch.stack((h, z), dim=1).repeat(1, 8, 1)


class Query:
    def __init__(self, arm, world, original):
        self.arm, self.world, self.original = arm, world, original

    @torch.no_grad()
    def __call__(self, z, state):
        if self.arm in ("A", "D"):
            return self.original(z, state)
        # Inspect one neutral transition without committing the resulting state.
        h, _ = self.world.step(z, state, z.new_zeros(len(z), 5, 2))
        return pack(self.arm, None, h, z)


class RoutedReadout(nn.Module):
    """All arms share the same zero-initialized residual adapter on frozen features."""

    def __init__(self, base, arm, rms):
        super().__init__()
        assert arm in ARMS and 0 < rms < 1e4
        self.arm, self.rms, self.base = arm, float(rms), base
        self.delta = nn.Parameter(torch.zeros(WIDTH, WIDTH, device=base.lift.device))

    @staticmethod
    def spatial(f):
        # Repeated-index scatter adds in BF16 can depend on CUDA scheduling.
        # Broadcast each region in raster order and reduce its four slots in backward.
        return (
            f.reshape(len(f), 4, 1, 4, 1, 960).expand(-1, 4, 2, 4, 2, -1).reshape(len(f), 64, 960)
        )

    def forward(self, w):
        assert not w.requires_grad and w.shape[1:] == (16, WIDTH)
        x = w if self.arm in ("A", "D") else w[:, : 2 if self.arm == "C" else 1]
        x = x + F.linear(x, self.delta)
        # Use the same frozen lifting matrices as TiedReadout.forward. The adapter
        # needs gradients through this operation, so use differentiable primitives.
        r = F.linear(x, self.base.unpool).reshape(len(w), x.shape[1], 16, WIDTH)
        f = F.linear(r, self.base.lift)
        f = F.rms_norm(torch.cat((f, f.mean(2, keepdim=True)), 2), (960,), eps=1e-6).bfloat16()
        if self.arm in ("A", "D"):
            return f
        # Every 2x2 spatial region has four positions. In C, two come from H
        # and two from Z. Nonvisual positions always get the pooled H in B/C.
        if self.arm == "C":
            pairs = f[:, :, :16].transpose(1, 2).reshape(len(w), 4, 1, 4, 2, 960)
            slots = pairs.expand(-1, 4, 2, 4, 2, -1).reshape(len(w), 64, 960)
        else:
            slots = self.spatial(f[:, 0, :16])
        return torch.cat((slots, f[:, 0, 16:].expand(-1, 49, -1)), 1)

    def layer(self, raw, scale, field, depth):
        if self.arm == "A":
            local = self.spatial(field[:, depth, :16])
            pooled = field[:, depth, 16:].expand(-1, 49, -1)
            return raw + scale * torch.cat((local, pooled), 1)
        # Remove both the direct visual vector and the image-dependent multiplier.
        # No other slot is masked, and action queries still see the same positions.
        nonvisual = raw[:, 64:]
        if self.arm == "D":
            local = self.spatial(field[:, depth, :16])
            pooled = field[:, depth, 16:].expand(-1, 49, -1)
        else:
            local, pooled = field[:, :64], field[:, 64:]
        visual = torch.full_like(scale[:, :64], self.rms) * local
        return torch.cat((visual, nonvisual + scale[:, 64:] * pooled), 1)


def install(net, actor, arm, rms):
    assert net.hybrid and len(net.parameters_for_sft()) == 155
    model = net.flow.vlm_with_expert
    model.readout = RoutedReadout(model.readout, arm, rms)
    if arm != "A":
        # Even before constructing a prefix, prevent a path from the grid.
        model.embed_image = torch.zeros_like
    actor.query = Query(arm, actor.world, actor.query)
    actor.net = net
    p = net.parameters_for_sft()
    assert len(p) == 156 and p[ADAPTER] is model.readout.delta
    assert sum(t.numel() for t in p.values()) == PARAMETERS
    return model.readout


class Batches:
    def __init__(self, dataset, arm, norm, z):
        self.dataset, self.arm = dataset, arm
        assert dataset.w.shape == (25650, 16, WIDTH)
        if arm in ("B", "C"):
            with torch.no_grad():
                self.h = norm(dataset.w[:, -1]).detach()
                self.z = z.to(self.h.device) if arm == "C" else None

    def load(self, index):
        v, taps, p, actions, mask = self.dataset.load(index)
        if self.arm in ("B", "C"):
            i = torch.as_tensor(index, device=v.device)
            taps = pack(self.arm, None, self.h[i], self.z[i] if self.arm == "C" else None)
        if self.arm != "A":
            v = torch.zeros_like(v)
        return v, taps, p, actions, mask
