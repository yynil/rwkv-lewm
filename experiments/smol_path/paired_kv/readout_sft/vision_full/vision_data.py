"""One card per independent SFT run. No cached vision or history during training."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from readouts import RoutedReadout


def past_indices(index, frame):
    """Only observations t-5, t-10, ... and their completed five-action segments."""
    depth = frame[index] // 5
    row, col = np.nonzero(np.arange(int(depth.max()))[:, None] < depth[None, :])
    past = index[col] - (depth[col] - row) * 5
    assert np.all(past + 5 <= index[col])
    return depth, row, col, past


def grid(front, rgb):
    pixels = front.prepare(rgb)
    vision = front.tower(pixel_values=pixels, patch_attention_mask=None).last_hidden_state
    return front.connector(vision)


class LiveReadout(RoutedReadout):
    """Use the current spatial weights, tied in reverse, on the F path."""

    def forward(self, w):
        assert w.shape[1:] == (16, 192) and self.arm == "A"
        x = w + F.linear(w, self.delta)
        enc = self.live_encoder
        r = F.linear(x, enc.pool[1].weight.T.contiguous()).reshape(len(w), 16, 16, 192)
        f = F.linear(r, enc.token[1].weight.T.contiguous())
        return F.rms_norm(torch.cat((f, f.mean(2, keepdim=True)), 2), (960,), eps=1e-6).bfloat16()


def differentiable_inputs(self, v, w, p):
    assert self.hybrid and w.shape == (len(v), 16, 192)
    self.flow.vlm_with_expert.observed = w
    return (
        [v],
        [torch.ones(len(v), dtype=torch.bool, device=v.device)],
        self.ids.expand(len(v), -1),
        self.valid.expand(len(v), -1),
        F.pad(p, (0, 30)),
    )


def enable(actor, arm):
    from types import MethodType

    net, tower = actor.net, actor.front.tower
    assert arm in ("E", "F") and len(net.parameters_for_sft()) == 156
    assert len(list(tower.parameters())) == 197
    net.flow.add_module("tuned_vision", tower.requires_grad_(True))
    assert len(net.parameters_for_sft()) == 353
    if arm == "E":
        return net
    m = actor.world.m
    assert m.dynamics.layout == "RRRLRRRL"
    vlm = net.flow.vlm_with_expert
    text = vlm.get_vlm_model().text_model
    # Prefix Q outputs are discarded. The suffix consumes normalized K and V.
    text.get_input_embeddings().requires_grad_(True)
    for layer in text.layers:
        for mod in (layer.input_layernorm, layer.self_attn.k_proj, layer.self_attn.v_proj):
            mod.requires_grad_(True)
    for name, module in (
        ("connector", actor.front.connector),
        ("encoder", m.encoder),
        ("projector", m.projector),
        ("actions", m.action_encoder),
        ("dynamics", m.dynamics),
    ):
        net.flow.add_module("tuned_" + name, module.requires_grad_(True))
    # The 16 residuals are read before the final norm. The first RWKV layer
    # supplies V to later layers and does not call its own v0/v1/v2 mix.
    m.dynamics.norm.requires_grad_(False)
    for name in ("v0", "v1", "v2"):
        getattr(m.dynamics.layers[0].att, name).requires_grad_(False)
    net.inputs = MethodType(differentiable_inputs, net)
    vlm.readout.__class__ = LiveReadout
    object.__setattr__(vlm.readout, "live_encoder", m.encoder)
    return net


def connected_taps(world, z, delta, depth):
    """One causal scan. Each example ends in a neutral, uncommitted query."""
    m = world.m
    batch = torch.arange(len(z), device=z.device)
    last = torch.as_tensor(depth, device=z.device)
    c = (delta.reshape(-1, 10) / 100 - world.mu) / world.std
    a = m.action_encoder(c).reshape_as(z)
    taps, handles = [], []

    def capture(mod, inputs):
        taps.append(inputs[0][batch, last])

    try:
        for j, layer in enumerate(m.dynamics.layers):
            if j:
                handles.append(layer.norm1.register_forward_pre_hook(capture))
            handles.append(layer.norm2.register_forward_pre_hook(capture))
        handles.append(m.dynamics.norm.register_forward_pre_hook(capture))
        m.dynamics(z, cond=a)
    finally:
        for handle in handles:
            handle.remove()
    assert len(taps) == 16
    return torch.stack(taps, 1).float()


class Live:
    def __init__(self, q, actor, arm):
        self.actor, self.arm = actor, arm
        self.dev = actor.pm.device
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

    def histories(self, index, v):
        from stem import group

        world = self.actor.world
        m = world.m
        assert not m.projector.training and not m.dynamics.training
        depth, row, col, past = past_indices(index, self.frame)
        assert np.array_equal(self.ep[past], self.ep[index[col]])
        self.n_frames += len(past) + len(index)

        def encode(y):
            return m.projector(m.encoder(group(y)))

        def previous(rgb):
            return encode(grid(self.actor.front, rgb))

        with torch.set_grad_enabled(self.arm == "F" and torch.is_grad_enabled()):
            current = encode(v)
            z = current.new_zeros(len(index), int(depth.max()) + 1, 192)
            delta = current.new_zeros((*z.shape[:2], 5, 2))
            if len(past):
                # Only recompute activations. Backpropagate across the entire prefix.
                chunks = self.rgb[past].split(24)
                old = torch.cat(
                    [
                        checkpoint(previous, x, use_reentrant=False)
                        if torch.is_grad_enabled()
                        else previous(x)
                        for x in chunks
                    ]
                )
                z[col, row] = old
                delta[col, row] = self.disp[past[:, None] + np.arange(5)]
            z[np.arange(len(index)), depth] = current
            return connected_taps(world, z, delta, depth)

    def load(self, index):
        self.actor.front.eval()
        # Keep pretraining BN running statistics fixed, but train affine parameters in F.
        self.actor.world.m.eval()
        v = checkpoint(lambda x: grid(self.actor.front, x), self.rgb[index], use_reentrant=False)
        assert v.requires_grad and v.shape == (len(index), 64, 960)
        w = self.histories(index, v)
        assert w.requires_grad == (self.arm == "F")
        idx = torch.as_tensor(index, device=self.dev)
        j = idx[:, None] + torch.arange(50, device=self.dev)
        tail = self.end[idx, None]
        return v, w, self.p[idx], self.a[j.minimum(tail)], j <= tail
