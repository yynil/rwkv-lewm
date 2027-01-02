"""Non-generative PushT policies. The same observations feed every arm."""

import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 32), nn.GELU())
        self.world = nn.Sequential(nn.LayerNorm(192), nn.Flatten())
        self.agent = nn.Sequential(nn.Linear(2, 128), nn.GELU())
        self.i = nn.Sequential(
            nn.Linear(32 * 64 + 3 * 192 + 128, 512), nn.LayerNorm(512), nn.GELU()
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(512, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(512, 512),
                )
                for _ in range(2)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 100))

    def forward(self, v, w, p):
        x = self.i(
            torch.cat(
                [self.patch(v.float()).flatten(1), self.world(w), self.agent((p - 256.0) / 100.0)],
                1,
            )
        )
        for block in self.blocks:
            x = x + block(x)
        return self.out(x).view(len(p), 50, 2)

    def act(self, v, w, p):
        return self(v, w, p) * 100.0 + p[:, None]


class Parallel(nn.Module):
    """Fifty learned parallel queries. No past labels or autoregressive action tokens."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 192))
        self.world = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 192))
        self.agent = nn.Linear(2, 192)
        self.slots = nn.Parameter(torch.randn(1, 118, 192) * 0.02)
        self.blocks = nn.ModuleList([Block() for _ in range(5)])
        self.out = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 2))

    def forward(self, v, w, p):
        x = torch.cat(
            (self.patch(v.float()), self.world(w), self.agent((p[:, None] - 256.0) / 100.0)), 1
        )
        x = torch.cat((x + self.slots[:, :68], self.slots[:, 68:].expand(len(p), -1, -1)), 1)
        for b in self.blocks:
            x = b(x)
        return self.out(x[:, 68:])


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 576))
        self.proj = nn.Linear(192, 192)
        self.ff = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 192)
        )

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 6, 32).permute(2, 0, 3, 1, 4).unbind()
        attn = ((q @ k.transpose(-2, -1)) * (32**-0.5)).softmax(-1)
        x = x + self.proj((attn @ v).transpose(1, 2).reshape(b, t, 192))
        return x + self.ff(x)


class Adapter(nn.Module):
    """Frozen native matrix plus a zero-initialized rank-eight update (alpha 16)."""

    def __init__(self, w):
        super().__init__()
        n, m = w.shape
        self.down = nn.Parameter(torch.empty(8, m, device=w.device).uniform_(-(m**-0.5), m**-0.5))
        self.up = nn.Parameter(torch.zeros(n, 8, device=w.device))

    def forward(self, w):
        return (w.float() + 2 * (self.up @ self.down)).to(w.dtype)


class Native(nn.Module):
    """Full adaptation keeps FP32 optimizer weights even for native BF16 layers."""

    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, x):
        return x.to(self.dtype)


def configure(module, low_rank):
    module.requires_grad_(not low_rank)
    for name, layer in list(module.named_modules()):
        if low_rank:
            if isinstance(layer, nn.Linear):
                parametrize.register_parametrization(layer, "weight", Adapter(layer.weight))
        else:
            for key, p in list(layer.named_parameters(recurse=False)):
                if p.dtype != torch.float32:
                    cast = Native(p.dtype)
                    setattr(layer, key, nn.Parameter(p.detach().float()))
                    parametrize.register_parametrization(layer, key, cast, unsafe=True)
    return [p for p in module.parameters() if p.requires_grad]


def policy_loss(plan, p, a, mask):
    assert plan.shape == a.shape == (len(p), 50, 2)
    assert mask.shape == a.shape[:2] and mask.dtype == torch.bool
    target = (a - p[:, None]) / 100.0
    err = F.smooth_l1_loss(plan.float(), target, beta=0.1, reduction="none")
    return (err * mask[:, :, None]).sum() / (2 * mask.sum())
