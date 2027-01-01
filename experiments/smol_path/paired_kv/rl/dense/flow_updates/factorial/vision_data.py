"""Online RGB for the A + trainable vision arm. Never reuse the frozen tower's history."""

import copy

import numpy as np
import torch


def past_indices(index, frame):
    """The five interleaved histories visit t mod 5, ..., t-5. No current or future label."""
    depth = frame[index] // 5
    row, col = np.nonzero(np.arange(int(depth.max()))[:, None] < depth[None, :])
    past = index[col] - (depth[col] - row) * 5
    assert np.all(past + 5 <= index[col])
    return depth, row, col, past


def grid(front, rgb):
    pixels = front.prepare(rgb)
    vision = front.tower(pixel_values=pixels, patch_attention_mask=None).last_hidden_state
    return front.connector(vision)


class Live:
    def __init__(self, q, actor, helper=None):
        self.actor = actor
        self.dev = actor.pm.device
        self.aux = helper
        self.replica = None
        if helper is not None:
            assert helper.index != self.dev.index
            with torch.cuda.device(helper):
                self.replica = copy.deepcopy(actor.front).to(helper).requires_grad_(False).eval()
        path = q.tower.ROOT / "data/rgb.bin"
        assert q.tower.sha(path) == q.tower.RGB and path.stat().st_size == 25650 * 96 * 96 * 3
        self.rgb = torch.from_numpy(np.memmap(path, np.uint8, mode="c", shape=(25650, 96, 96, 3)))
        ep, frame, ends, pos, act = q.demo_arrays()
        self.ep, self.frame = ep, frame
        self.end = torch.as_tensor(ends[ep], device=self.dev)
        self.disp = (act - pos).to(self.dev)
        self.p = (pos.to(self.dev) - actor.pm) / actor.ps
        self.a = (act.to(self.dev) - actor.am) / actor.ad
        self.n_frames = 0
        self.checked = False

    @torch.no_grad()
    def refresh(self):
        # The two GPUs in a pair have no P2P requirement. Only the primary owns an optimizer.
        if self.replica is None:
            return
        weights = list(self.actor.front.tower.parameters())
        target = list(self.replica.tower.parameters())
        with torch.cuda.device(self.aux):
            flat = torch.nn.utils.parameters_to_vector(weights).cpu().to(self.aux)
            torch.nn.utils.vector_to_parameters(flat, target)
            if not self.checked:
                assert all(
                    torch.equal(p.detach().cpu(), q.detach().cpu())
                    for p, q in zip(weights, target, strict=True)
                )

    @torch.no_grad()
    def histories(self, index, v):
        actor = self.actor
        depth, row, col, past = past_indices(index, self.frame)
        assert np.array_equal(self.ep[past], self.ep[index[col]])
        self.n_frames += len(past) + len(index)
        self.refresh()
        zs = []
        for j, ids in enumerate(np.array_split(past, max(1, (len(past) + 63) // 64))):
            if not len(ids):
                continue
            other = j % 2 == 0 and self.replica is not None
            device = self.aux if other else self.dev
            with torch.cuda.device(device):
                front = self.replica if other else actor.front
                y = front(self.rgb[ids])
            zs.append(y)
        if self.replica is not None and not self.checked and len(zs):
            idx = past[: len(zs[0])]
            local = actor.front(self.rgb[idx])
            assert (
                local.float() - zs[0].to(self.dev).float()
            ).norm() / local.float().norm() < 0.025
            self.checked = True
        current = actor.world.encode(v.detach())[1]
        z = current.new_zeros((int(depth.max()) + 1, len(index), current.shape[-1]))
        delta = current.new_zeros((len(z), len(index), 5, 2), dtype=torch.float32)
        if len(past):
            old = torch.cat([actor.world.encode(y.to(self.dev))[1] for y in zs])
            z[row, col] = old
            delta[row, col] = self.disp[past[:, None] + np.arange(5)]
        z[depth, np.arange(len(index))] = current
        state = None
        w = current.new_zeros((len(index), 16, 192), dtype=torch.float32)
        for step in range(len(z)):
            selected = np.flatnonzero(depth == step)
            if len(selected):
                taps = actor.query(z[step], state)
                w[selected] = taps[selected]
            if step + 1 < len(z):
                _, state = actor.world.step(z[step], state, delta[step])
        return w

    def load(self, index):
        front = self.actor.front
        front.eval()
        v = grid(front, self.rgb[index])
        assert v.requires_grad and v.shape == (len(index), 64, 960)
        w = self.histories(index, v)
        idx = torch.as_tensor(index, device=self.dev)
        j = idx[:, None] + torch.arange(50, device=self.dev)
        tail = self.end[idx, None]
        return v, w, self.p[idx], self.a[j.minimum(tail)], j <= tail


def enable(actor):
    net = actor.net
    assert len(net.parameters_for_sft()) == 156
    tower = actor.front.tower
    assert (
        len(list(tower.parameters())) == 197
        and sum(p.numel() for p in tower.parameters()) == 86433024
    )
    assert not any(
        x.requires_grad for m in (actor.front.connector, actor.world.m) for x in m.parameters()
    )
    net.flow.add_module("tuned_vision", tower.requires_grad_(True))
    assert len(net.parameters_for_sft()) == 353
    return net
