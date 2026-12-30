"""Two-stage GPipe and two tensor shards per stage for the Hybrid dynamics.

This module never partitions time. It expects the full sequence of latent and
action embeddings. BN and spectral objectives belong outside the microbatches.
"""

import copy
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from sequence import attend


def _transport(x, group=None):
    # Gloo host staging for the single-device correctness check only.
    return x.cpu() if x.is_cuda and dist.get_backend(group) == "gloo" else x


def _sum_(x, group):
    buf = _transport(x, group)
    dist.all_reduce(buf, group=group)
    if buf is not x:
        x.copy_(buf)


def _recv(x, peer):
    buf = torch.empty_like(x, device="cpu") if x.is_cuda and dist.get_backend() == "gloo" else x
    dist.recv(buf, src=peer)
    if buf is not x:
        x.copy_(buf)


class _Duplicate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, g):
        dx = g.contiguous().clone()
        _sum_(dx, ctx.group)
        return dx, None


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        y = x.contiguous().clone()
        _sum_(y, group)
        return y

    @staticmethod
    def backward(ctx, g):
        return g, None


def _slice(param, axis, lane, parts=1):
    if axis is None:
        return param
    assert param.size(axis) % (2 * parts) == 0
    return torch.cat([p.chunk(2, axis)[lane] for p in param.chunk(parts, axis)], dim=axis)


class SplitLinear(nn.Module):
    """Column projection followed by a row projection with one bias addition."""

    def __init__(self, layer, axis, group, parts=1):
        super().__init__()
        assert axis in (0, 1) and dist.get_world_size(group) == 2
        self.axis, self.group, self.parts = axis, group, parts
        lane = dist.get_rank(group)

        def shard(p, a):
            if p is None:
                return None
            return nn.Parameter(
                _slice(p.detach(), a, lane, parts).clone(), requires_grad=p.requires_grad
            )

        self.weight = shard(layer.weight, axis)
        self.bias = shard(layer.bias, 0 if axis == 0 else None)

    def forward(self, x):
        if self.axis == 0:
            return F.linear(_Duplicate.apply(x, self.group), self.weight, self.bias)
        y = _Sum.apply(F.linear(x, self.weight), self.group)
        return y if self.bias is None else y + self.bias.to(y.dtype)


class Stage(nn.Module):
    """Construct on CPU and transfer only the owned layers and parameter slices."""

    def __init__(self, model, stage, group):
        super().__init__()
        assert model.layout == "RRRLRRRL" and stage in (0, 1)
        self.stage, self.group = stage, group
        self.layers = nn.ModuleDict()
        for i in range(4 * stage, 4 * stage + 4):
            layer = copy.deepcopy(model.layers[i])
            if model.layout[i] == "R":
                # Three recurrent heads cannot be evenly split across two lanes.
                layer.ffn.key = SplitLinear(layer.ffn.key, 0, group)
                layer.ffn.value = SplitLinear(layer.ffn.value, 1, group)
            else:
                layer.attn.to_qkv = SplitLinear(layer.attn.to_qkv, 0, group, 3)
                layer.attn.heads //= 2
                layer.attn.to_out[0] = SplitLinear(layer.attn.to_out[0], 1, group)
                layer.mlp.net[1] = SplitLinear(layer.mlp.net[1], 0, group)
                layer.mlp.net[4] = SplitLinear(layer.mlp.net[4], 1, group)
            self.layers[str(i)] = layer
        self.norm = copy.deepcopy(model.norm) if stage else nn.Identity()
        self.eval()

    def shard_like(self, name, full):
        path, leaf = name.rsplit(".", 1)
        module = self.get_submodule(path)
        if not isinstance(module, SplitLinear):
            return full
        axis = module.axis if leaf == "weight" or module.axis == 0 else None
        return _slice(full, axis, dist.get_rank(self.group), module.parts)

    def forward(self, x, cond, first=None, state=None):
        if self.training:
            raise RuntimeError("This prototype checks gradients with dropout disabled.")
        assert (first is None) == (self.stage == 0)
        if state is None:
            state = (None,) * 4
        next_state = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for key, layer, old in zip(self.layers, self.layers.values(), state, strict=True):
                if int(key) % 4 == 3:
                    x, new = attend(layer, x, cond, old, True)
                else:
                    x, first, new = layer(x, cond, first, old)
                next_state.append(new)
            return self.norm(x).float(), first, tuple(next_state)


def split_mesh():
    assert dist.get_world_size() == 4
    rank = dist.get_rank()
    groups = [dist.new_group(lanes) for lanes in ([0, 1], [2, 3])]
    return rank // 2, groups[rank // 2]


def pipeline(stage, x, c, objective, microbatch, segment):
    """Execute fill/drain with a full-batch loss on stage two and manual boundary VJPs.

    Identical observations must enter the two tensor lanes. The first RWKV
    value stream and action embeddings cross the boundary with the residual.
    The gradient wire returns all three adjoints to stage one.
    """
    rank = dist.get_rank()
    assert rank // 2 == stage.stage and x.shape == c.shape and x.ndim == 3
    assert x.dtype == c.dtype == torch.float32 and len(x) > 0 and microbatch > 0 and segment > 0
    peer = rank ^ 2
    tape = []
    outputs = []
    states = []
    for left in range(0, len(x), microbatch):
        z = x[left : left + microbatch]
        u = c[left : left + microbatch]
        if stage.stage:
            wire = z.new_empty((3, *z.shape))
            _recv(wire, peer)
            z, u, v = wire.requires_grad_().unbind(0)
            if z.is_cuda:
                v = v.bfloat16()
        else:
            v = None
        ys = []
        values = []
        state = None
        for k in range(0, z.size(1), segment):
            sl = slice(k, k + segment)
            y, first, state = stage(z[:, sl], u[:, sl], None if v is None else v[:, sl], state)
            ys.append(y)
            if not stage.stage:
                values.append(first.float())
        states.append(state)
        h = torch.cat(ys, 1)
        if not stage.stage:
            wire = torch.stack([h, u, torch.cat(values, 1)])
            dist.send(_transport(wire.detach()), dst=peer)
        else:
            outputs.append(h)
        tape.append(wire)
    if stage.stage:
        result = torch.cat(outputs)
        loss = objective(result)
        assert loss.ndim == 0
        loss.backward()
        for wire in reversed(tape):
            dist.send(_transport(wire.grad.contiguous()), dst=peer)
        return result.detach(), states, loss.detach()
    for wire in reversed(tape):
        grad = torch.empty_like(wire)
        _recv(grad, peer)
        wire.backward(grad)
    return None, states, None
