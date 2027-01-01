"""Small, offline tests for temporal boundaries and the paired training contract."""

import numpy as np
import torch
from torch import nn
from types import SimpleNamespace as NS
from vision_data import past_indices, connected_taps
from vision_spec import JOBS, INITIAL, TENSORS, PARAMETERS


def check():
    assert JOBS == (("E", 1000), ("F", 1000), ("E", 2000), ("F", 2000))
    assert TENSORS["E"] < TENSORS["F"] and PARAMETERS["F"] > PARAMETERS["E"]
    assert all(len(bytes.fromhex(x)) == 32 for x in INITIAL.values())
    frames = np.r_[np.arange(9), np.arange(17), np.arange(3)]
    example = np.array([0, 8, 9, 13, 20, 25, 27])
    depth, row, col, past = past_indices(example, frames)
    for j, t in enumerate(example):
        assert list(past[col == j]) == list(range(t - depth[j] * 5, t, 5))
        assert all(t - frames[t] <= s and s + 5 <= t for s in past[col == j])
    assert len(past_indices(np.array([0, 9, 26]), frames)[-1]) == 0

    class Scan(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            for _ in range(8):
                block = nn.Module()
                block.norm1, block.norm2 = nn.Identity(), nn.Identity()
                self.layers.append(block)
            self.norm = nn.Identity()

        def forward(self, x, cond):
            x = (x + cond).cumsum(1)
            for layer in self.layers:
                x = layer.norm1(x)
                x = layer.norm2(x + 1) + 1
            return self.norm(x)

    rng = torch.Generator().manual_seed(207)
    dyn = Scan()
    world = NS(m=NS(dynamics=dyn, action_encoder=nn.Linear(10, 192)), mu=0.0, std=1.0)
    z = torch.randn((7, 4, 192), generator=rng, requires_grad=True)
    delta = torch.randn((7, 4, 5, 2), generator=rng, requires_grad=True)
    taps = connected_taps(world, z, delta, depth)
    assert taps.shape == (7, 16, 192)
    taps.sum().backward()
    for q in (z, delta):
        live = q.grad.flatten(2).abs().sum(-1) > 0
        assert torch.equal(live, torch.arange(4)[None, :] <= torch.tensor(depth)[:, None])
    with torch.no_grad():
        z[torch.arange(4)[None, :] > torch.tensor(depth)[:, None]] += 1000
        assert torch.equal(taps, connected_taps(world, z, delta, depth))
    assert not any(m._forward_pre_hooks for m in dyn.modules())


if __name__ == "__main__":
    check()
