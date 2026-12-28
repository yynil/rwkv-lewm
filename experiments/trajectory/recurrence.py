"""Segment VJPs. Full forwards include all earlier actions in both arms."""

import torch
from dynamics import map_state
from episodes import compact, pack, edges


def flat(s):
    return [x for layer in s for x in layer] if s is not None else []


def advance(model, z, actions, sizes, state, fill=0.0):
    n = sum(sizes)
    assert len(z) == len(actions) == n
    # No batch/time statistics in Dynamics. Suffixes are strictly causal.
    out, end = model.dynamics(
        pack(z, sizes, fill), state, pack(model.action_encoder(actions), sizes, fill)
    )
    return compact(out, sizes), end


class Tape:
    """Keep short graphs and explicitly pass state cotangents in reverse order."""

    def __init__(self, model, z, actions, counts, truncated):
        self.model = model
        self.z = z
        self.actions = actions
        self.truncated = truncated
        self.state = None
        self.history = []
        self.counts = counts
        self.offset = 0
        self.carry_grad = []
        self.links = []

    def forward(self, t, sizes):
        next_t = t + len(sizes) + 1
        live = self.counts[next_t] if next_t < len(self.counts) else 0
        i = self.offset
        j = i + sum(sizes)
        inbound = self.state
        y, end = advance(self.model, self.z[i:j], self.actions[i:j], sizes, inbound)
        # A row that ends in the middle of this block is never reused. Only
        # complete, continuing rows pass any matrix or shift to the next one.
        out = map_state(end, lambda q: q[:live]) if live else None
        self.history.append((y, out, inbound, i, j))
        self.state = map_state(out, lambda q: q.detach().requires_grad_(not self.truncated))
        self.offset = j

    def readout(self):
        assert self.state is None and self.offset == len(self.z)
        return torch.cat([e[0].detach() for e in self.history]).requires_grad_()

    def reverse(self, grad):
        y, out, inputs, i, j = self.history.pop()
        ys, gs = [y], [grad[i:j]]
        if not self.truncated:
            assert len(flat(out)) == len(self.carry_grad)
            ys += flat(out)
            gs += self.carry_grad
        torch.autograd.backward(ys, gs)
        if not self.truncated:
            self.carry_grad = [x.grad for x in flat(inputs)]
            if self.carry_grad:
                assert all(q is not None for q in self.carry_grad)
                self.links.append(torch.stack([q.norm() for q in self.carry_grad]).norm())


def direct(model, z, actions, counts, truncated, fill=0.0):
    # Single autograd graph, independent of manual state gradient transfer.
    state = None
    outputs = []
    i = 0
    for t, sizes in edges(counts):
        j = i + sum(sizes)
        s = map_state(state, lambda x: x[: sizes[0]].detach() if truncated else x[: sizes[0]])
        y, state = advance(model, z[i:j], actions[i:j], sizes, s, fill)
        outputs.append(y)
        i = j
    return torch.cat(outputs)
