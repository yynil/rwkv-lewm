"""Extend the 64-step action prefix head for 128-step, goal-free continuation."""

import numpy as np
import torch
from torch import nn

import prefix_jepa as short

LENGTH = 128
REPORT = (*short.REPORT, LENGTH)
HORIZONS = (4, 8, 16, 32, 64, 128)


def windows(rows, epoch, length=LENGTH):
    """Non-overlapping windows within an episode. Epoch zero fixes validation anchors."""
    rng = np.random.default_rng(4011 + epoch)
    items = []
    for i, row in enumerate(rows):
        n = row["length"]
        start = int(rng.integers(0, n % length + 1)) if epoch else 0
        items.extend((i, j) for j in range(start, n - length + 1, length))
    if epoch:
        rng.shuffle(items)
    return items


class LongPrefix(short.PrefixHead):
    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(self.pos.detach().repeat(1, 2, 1))
        for block in self.blocks:
            block.future = torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1)

    def forward(self, z, previous, actions, last_only=False):
        b, t, width = actions.shape
        assert 1 <= t <= LENGTH and width == short.WIDTH
        assert z.shape == previous.shape == (b, width)
        context = self.anchor(z) + self.memory(previous)
        x = self.blocks(actions + self.pos[:, :t] + context[:, None])
        return self.outcome(x[:, -1:] if last_only else x)


def extend(model, optimizer):
    """Apply once after restoring the short checkpoint and its AdamW state."""
    old = model.prefix
    assert old.pos.shape == (1, 64, short.WIDTH)
    with torch.random.fork_rng(devices=[]):
        head = LongPrefix().to(device=old.pos.device, dtype=old.pos.dtype)
    weights = old.state_dict()
    weights["pos"] = weights["pos"].repeat(1, 2, 1)
    head.load_state_dict(weights, strict=True)
    head.train(old.training)
    replacements = {p: head.get_parameter(k) for k, p in old.named_parameters()}
    moved = set()
    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if p not in replacements:
                continue
            q = replacements[p]
            moved.add(p)
            group["params"][i] = q
            if p in optimizer.state:
                state = optimizer.state.pop(p)
                if p is old.pos:
                    for k, v in list(state.items()):
                        if torch.is_tensor(v) and v.shape == p.shape:
                            state[k] = torch.cat((v, torch.zeros_like(v)), dim=1)
                optimizer.state[q] = state
    assert moved == set(replacements)
    model.prefix = head


def prefix_loss(model, z, actions, teacher, stats, check=False):
    """Use the full control prefix and a second query starting after 64 real steps."""
    assert z.shape[1] == LENGTH + 1 and actions.shape[1] == teacher.shape[1] == LENGTH
    values = []
    for j in (0, LENGTH // 2):
        current = z[:, j]
        previous = teacher[:, j - 1] if j else torch.zeros_like(current)
        pred = short.query(model, current, previous, actions[:, j:])
        target = z[:, j + 1 :]
        errors = (pred - target).square().mean((0, 2))
        if not j:
            stats.update({f"direct{k}": errors[k - 1].detach() for k in REPORT})
        else:
            stats["direct_history64"] = errors[-1].detach()
        if check:
            g = torch.autograd.grad(errors[-1], target, retain_graph=True)[0][:, -1]
            expected = 2 * (target[:, -1] - pred[:, -1]) / current.numel()
            torch.testing.assert_close(g, expected, rtol=1e-5, atol=1e-10)
            assert g.norm(dim=-1).min() > 0
        values.append(errors)
    loss = torch.cat(values).mean()
    stats["direct"] = loss.detach()
    stats["direct_loss"] = short.DIRECT_WEIGHT * loss.detach()
    return short.DIRECT_WEIGHT * loss
