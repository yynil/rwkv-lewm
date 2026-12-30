"""Fold a 2x2 Hybrid pipeline into an existing four-way data-parallel step.

Only the teacher branch is partitioned. The recursive auxiliary branch and
optimizer still use the dense weights. Each original data rank supplies one
microbatch, retains its own RNG stream and receives its own readouts. There is
no temporal detach. Only boundary tensors survive until the reverse pass.
"""

import copy
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from parallel_hybrid import _Duplicate, _transport, _recv, split_mesh
from sequence import attend


def _gather(x, group=None):
    buf = _transport(x.contiguous(), group)
    chunks = [torch.empty_like(buf) for _ in range(dist.get_world_size(group))]
    dist.all_gather(chunks, buf, group=group)
    return torch.stack(chunks).to(x.device)


def _broadcast(x, src):
    buf = _transport(x)
    dist.broadcast(buf, src)
    return buf.to(x.device)


def _get(device):
    return (
        torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
    ).to(device)


def _set(state):
    if state.is_cuda:
        torch.cuda.set_rng_state(state.cpu(), state.device)
    else:
        torch.set_rng_state(state.clone())


class _Join(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.lane = dist.get_rank(group)
        pieces = _gather(x, group)
        return torch.cat(pieces.unbind(0), -1)

    @staticmethod
    def backward(ctx, g):
        return g.chunk(2, -1)[ctx.lane].contiguous(), None


class _Expansion(nn.Module):
    """Column-parallel GEMM. Gather before dropout to preserve native mask shapes."""

    def __init__(self, original, group):
        super().__init__()
        self.group = group
        lane = dist.get_rank(group)
        assert original.out_features % 2 == 0

        def half(p):
            if p is not None:
                return nn.Parameter(p.detach().chunk(2, 0)[lane], requires_grad=p.requires_grad)

        self.weight, self.bias = half(original.weight), half(original.bias)

    def forward(self, x):
        return _Join.apply(
            F.linear(_Duplicate.apply(x, self.group), self.weight, self.bias), self.group
        )


class TrainStage(nn.Module):
    """Share storage with the in-place optimizer but keep VJPs off its .grad buffers."""

    def __init__(self, model, index, group):
        super().__init__()
        assert model.layout == "RRRLRRRL" and index in (0, 1)
        self.index, self.group, self.lane = index, group, dist.get_rank(group)
        self.layers = nn.ModuleDict()

        def alias(layer):
            return copy.deepcopy(
                layer,
                {
                    id(p): nn.Parameter(p.detach(), requires_grad=p.requires_grad)
                    for p in layer.parameters()
                },
            )

        for i in range(4 * index, 4 * index + 4):
            block = alias(model.layers[i])
            if model.layout[i] == "R":
                block.ffn.key = _Expansion(block.ffn.key, group)
            else:
                block.mlp.net[1] = _Expansion(block.mlp.net[1], group)
                block.attn.to_qkv = _Expansion(block.attn.to_qkv, group)
            self.layers[str(i)] = block
        self.norm = alias(model.norm) if index else nn.Identity()
        self.train(model.training)
        master = dict(model.named_parameters())
        self.partial = set()
        for n, p in self.named_parameters():
            orig = master[n]
            if isinstance(self.get_submodule(n.rsplit(".", 1)[0]), _Expansion):
                self.partial.add(n)
                orig = orig.chunk(2, 0)[self.lane]
            assert p.shape == orig.shape and p.data_ptr() == orig.data_ptr()

    def forward(self, x, c, v, past):
        cache = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            for i, (key, block) in enumerate(self.layers.items()):
                old = None if past is None else past[i]
                if int(key) % 4 == 3:
                    x, new = attend(block, x, c, old, True)
                else:
                    x, v, new = block(x, c, v, old)
                cache.append(new)
            return self.norm(x).float(), v, tuple(cache)

    def unpack(self, names, grads):
        # The caller's existing optimizer averages across all four data ranks
        # once. Replicated terms contribute from lane zero only.
        for name in names:
            g = grads.get(name)
            if name in self.partial and g is not None:
                dense = g.new_zeros((g.size(0) * 2, *g.shape[1:]))
                dense.chunk(2, 0)[self.lane].copy_(g)
                yield dense
            elif self.lane:
                yield None
            else:
                yield g


def _piece(stage, data, c, cache):
    if stage.index == 0:
        x, v = data, None
    else:
        x, v = data.unbind(0)
        if x.is_cuda:
            v = v.bfloat16()
    y, first, cache = stage(x, c, v, cache)
    return (y if stage.index else torch.stack((y, first.float()))), cache


class _Teacher(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, stage, names, boundary, *params):
        assert x.ndim == 3 and x.shape == c.shape and x.shape[1] % 2 == 0
        assert x.dtype == c.dtype == torch.float32 and x.device == c.device
        rank = dist.get_rank()
        assert rank // 2 == stage.index and rank % 2 == stage.lane
        peer = rank ^ 2
        n, t, d = x.shape
        xs = _gather(x)
        if stage.index:
            del xs
        cs = _gather(c)
        cursors = _gather(_get(x.device))
        outputs = x.new_empty((4, n, t, d))
        past = [None] * 4
        saved = []
        for start in (0, t // 2):
            sl = slice(start, start + t // 2)
            ended = []
            block = []
            for i in range(4):
                if not stage.index:
                    data = xs[i, :, sl]
                    rng = cursors[i]
                else:
                    data = x.new_empty((2, n, t // 2, d))
                    rng = torch.empty_like(cursors[i])
                    _recv(data, peer)
                    _recv(rng, peer)
                _set(rng)
                y, past[i] = _piece(stage, data, cs[i, :, sl], past[i])
                if stage.index:
                    outputs[i, :, sl].copy_(y)
                    ended.append(_get(x.device))
                else:
                    dist.send(_transport(y.contiguous()), dst=peer)
                    dist.send(_transport(_get(x.device)), dst=peer)
                block.append((data, rng))
            saved.append(block)
            cursors = _broadcast(
                torch.stack(ended) if stage.index else torch.empty_like(cursors), 2
            )
        _set(cursors[rank])
        ctx.stage, ctx.names, ctx.boundary = stage, names, boundary
        ctx.save_for_backward(cs, *(a for block in saved for pair in block for a in pair), *params)
        return _broadcast(outputs, 2)[rank].clone()

    @staticmethod
    def backward(ctx, dy):
        stage = ctx.stage
        rank = dist.get_rank()
        peer = rank ^ 2
        cs, *snapshot = ctx.saved_tensors
        grad = _gather(dy)
        result = cs.new_empty((4, 2, *dy.shape))
        names, params = zip(
            *[(k, v) for k, v in stage.named_parameters() if v.requires_grad], strict=True
        )
        total = {}
        ctx.boundary.clear()
        rng = _get(dy.device)
        try:
            for i in reversed(range(4)):
                with torch.enable_grad():
                    cond = cs[i].detach().requires_grad_()
                    past = None
                    inputs = []
                    out = []
                    for j, u in enumerate(cond.chunk(2, 1)):
                        off = (4 * j + i) * 2
                        z = snapshot[off].detach().requires_grad_()
                        _set(snapshot[off + 1])
                        inputs.append(z)
                        y, past = _piece(stage, z, u, past)
                        out.append(y)
                        if j == 0:
                            bridge = tuple(a for layer in past for a in layer)
                    y = torch.cat(out, dim=1 if stage.index else 2)
                if stage.index:
                    seed = grad[i]
                else:
                    adj = dy.new_empty((3, *dy.shape))
                    _recv(adj, peer)
                    seed = adj[:2]
                grads = torch.autograd.grad(
                    y, (*inputs, cond, *bridge, *params), seed, allow_unused=True
                )
                du = grads[2]
                dx = torch.cat(grads[:2], dim=2 if stage.index else 1)
                if stage.index:
                    dist.send(_transport(torch.cat((dx, du[None]))), dst=peer)
                else:
                    result[i, 0].copy_(dx)
                    result[i, 1].copy_(du + adj[2])
                # Keep only detached boundary values and their measured adjoints.
                states = []
                for v, g in zip(bridge, grads[3 : 3 + len(bridge)], strict=True):
                    assert g is not None
                    s = v.detach()
                    s.grad = g.detach()
                    states.append(s)
                ctx.boundary.append(tuple(states))
                for k, g in zip(names, grads[3 + len(bridge) :], strict=True):
                    if g is not None:
                        if k in total:
                            total[k].add_(g)
                        else:
                            total[k] = g.detach().clone()
                del grads, out, past, inputs, bridge, y
        finally:
            _set(rng)
        local = _broadcast(result, 0)[rank].clone()
        return local[0], local[1], None, None, None, *stage.unpack(ctx.names, total)


class Teacher:
    def __init__(self, model):
        idx, tp = split_mesh()
        self.stage = TrainStage(model, idx, tp)
        self.model = model
        self.names, self.params = zip(*model.named_parameters(), strict=True)

    def __call__(self, x, c):
        self.stage.train(self.model.training)
        self.boundary = []
        out = _Teacher.apply(x, c, self.stage, self.names, self.boundary, *self.params)
        return out, self.boundary

    def boundary_norm(self):
        """Mean L2 over the original data ranks, combining both stages once."""
        norms = torch.stack(
            [torch.stack([s.grad.square().sum() for s in group]).sum() for group in self.boundary]
        )
        assert len(norms) == 4
        from parallel_hybrid import _sum_

        _sum_(norms, None)
        return (norms / 2).sqrt().mean()
