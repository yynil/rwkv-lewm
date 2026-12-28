"""Eight matched LeWM-conditioned layers with functional episode state."""

import importlib.util
from functools import lru_cache
from types import SimpleNamespace

import dynamics
import stateful
import torch
from lewm_module import ConditionalBlock, modulate
from pair import SEED
from torch import nn
from torch.nn import functional as F

D = 192
WINDOW = 3  # includes the current five-action token
LAYOUT = {"Full": "F" * 8, "RWKV": "R" * 8, "Hybrid": "RRRL" * 2}
assert LAYOUT["Hybrid"].count("R") == 3 * LAYOUT["Hybrid"].count("L")
assert {len(s) for s in LAYOUT.values()} == {8}


def x070_block(fused):
    # Like the opt-in adapter, keep DEPTH and the scan binding private to this model.
    spec = importlib.util.spec_from_file_location("_episode_x070", dynamics.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DEPTH = 8
    if fused:
        mod.scan = stateful.scan
    return mod.X070


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def position_tables(device, width, nq, nk, local):
    # Tables contain no examples, weights, or state. Also safe after inference-mode CEM.
    col = torch.arange(nk, device=device)
    freq = 10000.0 ** (-torch.arange(0, width, 2, device=device).float() / width)
    angle = col.float()[:, None] * freq
    lag = col[-nq:, None] - col[None, :]
    forbidden = lag < 0
    if local:
        forbidden = forbidden | (lag >= WINDOW)
    return angle.cos(), angle.sin(), forbidden


def rotate(t, cos, sin):
    c, s = cos[-t.size(2) :], sin[-t.size(2) :]
    x, y = t.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((x * c - y * s, x * s + y * c), -1).flatten(-2).to(t.dtype)


def attend(block, x, c, past, local):
    """Store unrotated K,V. Rebase both Q and K together when dropping an old prefix."""
    a = block.attn
    sx, cx, gx, sy, cy, gy = block.adaLN_modulation(c).chunk(6, -1)
    u = a.norm(modulate(block.norm1(x), sx, cx))
    q, k, v = (t.unflatten(-1, (a.heads, -1)).transpose(1, 2) for t in a.to_qkv(u).chunk(3, dim=-1))
    if past is not None:
        k = torch.cat((past[0], k), dim=2)
        v = torch.cat((past[1], v), dim=2)
    cos, sin, forbidden = position_tables(x.device, k.size(-1), q.size(2), k.size(2), local)
    logits = (rotate(q, cos, sin) @ rotate(k, cos, sin).transpose(-1, -2)).float() * a.scale
    weights = logits.masked_fill(forbidden, -torch.inf).softmax(-1)
    z = F.dropout(weights, p=a.dropout, training=a.training).to(v.dtype) @ v
    x = x + gx * a.to_out(z.transpose(1, 2).flatten(2))
    x = x + gy * block.mlp(modulate(block.norm2(x), sy, cy))
    cache = tuple(t[:, :, 1 - WINDOW :].clone() for t in (k, v)) if local else (k, v)
    return x, cache


class EpisodeDynamics(nn.Module):
    def __init__(self, arm, fused):
        super().__init__()
        self.layout = LAYOUT[arm]
        self.rwkv = "R" in self.layout
        self.cfg = SimpleNamespace(input_dim=D)
        self.layers = nn.ModuleList()
        recurrent = x070_block(fused) if self.rwkv else None
        # Identical initial weights at every shared depth, regardless of earlier layer types.
        with torch.random.fork_rng(devices=[]):
            for i, kind in enumerate(self.layout):
                torch.random.default_generator.manual_seed(SEED + 100 + i)
                block = ConditionalBlock(D, 16, 64, 2048, dropout=0.1)
                self.layers.append(recurrent(i, block) if kind == "R" else block)
        self.norm = nn.LayerNorm(D)

    def forward(self, x, state=None, cond=None):
        assert cond.shape == x.shape and x.size(1) > 0
        if state is None:
            state = (None,) * len(self.layers)
        updated = []
        first = None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for kind, layer, old in zip(self.layout, self.layers, state, strict=True):
                if kind == "R":
                    x, first, new = layer(x, cond, first, old)
                else:
                    x, new = attend(layer, x, cond, old, kind == "L")
                updated.append(new)
            return self.norm(x).float(), tuple(updated)

    def step(self, x_t, state, cond_t):
        y, state = self(x_t[:, None], state, cond_t[:, None])
        return y[:, 0], state
