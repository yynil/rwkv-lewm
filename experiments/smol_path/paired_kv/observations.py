"""Prepare causal, frozen, layerwise PushT histories for paired training."""

import torch
import numpy as np
from layer_kv import LayerReadout


@torch.no_grad()
def histories(world, grid, q):
    ep, frame, ends, pos, act = q.demo_arrays()
    assert len(grid) == len(pos) == 25650 and grid.shape[1:] == (64, 960)
    z = torch.cat([world.encode(v.cuda())[1] for v in grid.split(128)])
    pos, act = pos.cuda(), act.cuda()
    query = LayerReadout(world)
    first = np.flatnonzero(frame < 5)
    last = ends[ep[first]]
    state = None
    taps = z.new_zeros(len(z), 16, 192)
    seen = np.zeros(len(z), bool)
    for j in range(0, int(max(frame)) + 1, 5):
        valid = first + j <= last
        k = np.where(valid, first + j, first)
        dst = k[valid]
        assert not seen[dst].any() and (frame[dst] // 5 == j // 5).all()
        # Read now. Only after this point can any action at k or later enter the state.
        taps[dst] = query(z[k], state)[valid]
        seen[dst] = True
        advance = first + j + 5 <= last
        if not advance.any():
            break
        ix = np.where(advance, k, 0)[:, None] + np.arange(5)
        assert np.all(ep[ix[advance]] == ep[k[advance], None])
        delta = (act[ix] - pos[ix]).masked_fill_(
            torch.as_tensor(~advance, device="cuda")[:, None, None], 0.0
        )
        _, state = world.step(z[k], state, delta)
    assert seen.all() and torch.isfinite(taps).all()
    # Replay single-phase histories at a different batch size, like evaluation.
    starts = np.flatnonzero(frame == 0)
    ids = starts[ends - starts >= 50][:25]
    assert len(ids) == 25
    state = None
    errors = []
    for j in range(0, 51, 5):
        k = ids + j
        obs = world.encode(grid[k].cuda())[1]
        actual = query(obs, state)
        errors.append(float((actual - taps[k]).norm() / actual.norm().clamp_min(1e-8)))
        if j < 50:
            ix = k[:, None] + np.arange(5)
            _, state = world.step(obs, state, act[ix] - pos[ix])
    assert max(errors) < 0.025, errors
    return taps.cpu(), dict(frames=len(z), examples=len(ids) * 11, replay_max_relative=max(errors))


class Batches:
    def __init__(self, grid, states, rank, q):
        _, epframe, ends, p, a = q.demo_arrays()
        ep = np.cumsum(epframe == 0) - 1
        self.ends = torch.tensor(ends[ep], device="cuda")
        pm, ps, am, ad = q.stat()
        self.p = (p.cuda() - pm) / ps
        self.a = (a.cuda() - am) / ad
        self.grid = grid
        self.w = states.cuda()
        assert self.w.shape == (len(p), 16, 192) and not self.w.requires_grad
        self.rank = rank

    def indices(self, epoch):
        return (
            np.random.default_rng(1000 + epoch)
            .permutation(len(self.grid))[: 50 * 512]
            .reshape(50, 4, 128)[:, self.rank]
        )

    def load(self, index):
        v = self.grid[torch.as_tensor(index)].cuda(non_blocking=True)
        ids = torch.as_tensor(index, device="cuda")
        j = ids[:, None] + torch.arange(50, device="cuda")
        end = self.ends[ids, None]
        return v, self.w[ids], self.p[ids], self.a[j.minimum(end)], j <= end
